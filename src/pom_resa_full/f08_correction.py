"""F08 external-review correction: F-off fallback after qualification failure.

Does not rerun F08 tasks, retune F, activate F, or implement P-F09.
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
from pom_resa_full.config import load_f08_fallback_config, load_phase_c_config, load_phase_e_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _oracle_canary, _peak_alloc_bytes
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME
from pom_resa_full.f04_runner import _f03_basic_binding_regression
from pom_resa_full.f05_correction import load_split_s_modules
from pom_resa_full.f06_correction import (
    F05_HANDOFF_STATE_HASH,
    F05_S_HASH,
    R_WEIGHTS_NAME,
    STATIC_MODULE_NAMES,
    unresolved_governance_requirement,
    verify_paths,
)
from pom_resa_full.f06_correction import (
    fallback_checkpoint_dir as f06_fallback_checkpoint_dir,
)
from pom_resa_full.f07_runner import ADMISSION_WEIGHTS_NAME, RETENTION_WEIGHTS_NAME
from pom_resa_full.memory.admission import AlwaysWriteAdmission, LearnedAdmission
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic, NoOpFastPlastic
from pom_resa_full.memory.governance import AlwaysUseEGovernance, StatelessTrustGovernance
from pom_resa_full.memory.retention import LearnedRetention, RecencyRetention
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
    STAGE_D_USD,
    ResourceLedger,
    accounting_spend_entry,
    load_provider_quote,
    scientific_spend_entry,
)

F08_IMPL_COMMIT = "268ccdc91e58aafa9010b5339f65e07e000caedf"
F08_REPORT_COMMIT = "eecd2df6c866a7f25d48ce320fc06ac7b7155b14"
F08_PRIOR_CUMULATIVE_USD = 8.33
F08_C01_DELTA_USD = 5.52
F08_C01_CUMULATIVE_USD = 13.85
CHECKPOINT_NAME = "F08_fallback_E_Cpsi_S_v1"
F08_REPORT_SHA256 = "aeb146acc71ac17e48105efe353df804acc89c25d96a223e4b5ffe782294ebb1"
F06_GOVERNANCE_BLOCKER_SHA256 = "e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb"
F06_FALLBACK_HANDOFF_SHA256 = "7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f"
F08_SCIENTIFIC_MANIFEST_SHA256 = "c75c86353109ca395b4526b201b5b700b0501c8d8abf1b2e23a94b29f66df484"
FORBIDDEN_STATIC = (
    R_WEIGHTS_NAME,
    ADMISSION_WEIGHTS_NAME,
    RETENTION_WEIGHTS_NAME,
)
F_TRAJECTORY_FIELDS = ("fast_weights", "momentum", "update_acc", "step_counter")

HISTORICAL_F08_SHA256 = {
    "configs/resa_full/phase_f.yaml": (
        "d189ec052703e15222841ad4ca8dbd9a580abb47ea31f2e78440d8c2d4659230"
    ),
    "artifacts/resa_full/F08/f_state_census.json": (
        "5f360a63ca038073b45d184bdcce3079904b5e7ac173bc7a0565467280e3f236"
    ),
    "artifacts/resa_full/F08/f_restore_report.md": (
        "a969c23457e43e1074fadadc76987a11344eb8f9abb2b0488d722b8c9712eb60"
    ),
    "artifacts/resa_full/F08/f_restore.json": (
        "e817ceb963d596bce539e076b38c570d016deda91b3bd80c3d2ccb0085ce4a43"
    ),
    "artifacts/resa_full/F08/e_vs_f.csv": (
        "0e9a04f9aba1902df8afb3ca42ba179da77cc9a9ee377f550ac6d66826332422"
    ),
    "artifacts/resa_full/F08/f_donor_swap.csv": (
        "28cb696724561a3c57fef4066d5a3bac7a5dbf1955f8521a4cc313af4abf8075"
    ),
    "artifacts/resa_full/F08/summary.json": (
        "414f2d94724435934c02d37c315d5ebd59947d3d7cadebf9b11430883c9341d3"
    ),
    "artifacts/resa_full/F08/quality_gates.txt": (
        "80d6e66c82191675096913b9b96abe136ede7c4ea80f8cf18d154cb2ff36a34b"
    ),
    "artifacts/resa_full/F08/manifest.json": F08_SCIENTIFIC_MANIFEST_SHA256,
}

HISTORICAL_F08_SNAPSHOT_SHA256 = {
    "artifacts/resa_full/F08/census_snapshot/state.json": (
        "ba8cba53c1eb6c8d35c4456f9ead837c505eabddf2c1550ef49b4435a5180e5c"
    ),
    "artifacts/resa_full/F08/census_snapshot/tensors.safetensors": (
        "f776d3614039a1d2ee3fc34110a6770d872ca6aeefc85c1ba522d9af4a84deca"
    ),
    "artifacts/resa_full/F08/restore_snapshot/state.json": (
        "cfd9419f86746a401a45ffb2356123c93b7895f3a992296e0f8f8ea4966afe41"
    ),
    "artifacts/resa_full/F08/restore_snapshot/tensors.safetensors": (
        "16ead6087bcf07a13ef6b4fa3cb5dfaaa646de226735d355a42c4aa529230705"
    ),
}


def correction_dir() -> Path:
    return artifacts_dir() / "F08_external_review_correction_001"


def fallback_checkpoint_dir() -> Path:
    return artifacts_dir() / "checkpoints" / CHECKPOINT_NAME


def fallback_config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "f08_fallback_handoff.yaml"


def f06_governance_blocker_path() -> Path:
    return (
        artifacts_dir()
        / "F06_external_review_correction_001"
        / "unresolved_governance_requirement.json"
    )


def verify_historical_f08_hashes(*, root: Path | None = None) -> dict[str, str]:
    return verify_paths(HISTORICAL_F08_SHA256, root=root)


def verify_historical_f08_snapshots(*, root: Path | None = None) -> dict[str, str]:
    return verify_paths(HISTORICAL_F08_SNAPSHOT_SHA256, root=root)


def verify_f08_report_unchanged(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    path = repo / "docs" / "progress" / "resa_full" / "p_f08_report.md"
    digest = sha256_file(path)
    if digest != F08_REPORT_SHA256:
        raise InvalidConfigError(f"historical F08 report mutated: {digest} != {F08_REPORT_SHA256}")
    return digest


def verify_f06_governance_blocker_unchanged(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    path = (
        repo
        / "artifacts"
        / "resa_full"
        / "F06_external_review_correction_001"
        / "unresolved_governance_requirement.json"
    )
    digest = sha256_file(path)
    if digest != F06_GOVERNANCE_BLOCKER_SHA256:
        raise InvalidConfigError(f"F06-C01 governance blocker mutated: {digest}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "unresolved":
        raise InvalidConfigError("F06-C01 governance blocker status must remain unresolved")
    if payload.get("release_candidate_blocker") is not True:
        raise InvalidConfigError("F06-C01 governance blocker must remain a release blocker")
    if payload.get("revisit_required_by") != "P-F09":
        raise InvalidConfigError("F06-C01 governance blocker revisit_required_by must remain P-F09")
    expected = unresolved_governance_requirement()
    if payload != expected:
        raise InvalidConfigError("F06-C01 governance blocker payload drifted")
    return digest


def fast_plastic_complementary_lane() -> dict[str, Any]:
    """Optional complementary F lane. Failed qualification is not a release blocker."""
    return {
        "capability": "fast_plastic_complementary_lane",
        "status": "not_earned",
        "current_mechanism": "F08 mone_delta_v1",
        "downstream_active": False,
        "release_candidate_blocker": False,
        "reason": (
            "F is an optional complementary carrier and is excluded if it "
            "provides no nonredundant utility."
        ),
        "f_earned": False,
        "f_active": False,
        "enable_F": False,
        "do_not_require_rescue_before_release": True,
        "do_not_schedule_architecture_search": True,
        "preserve_f08_as_negative_result": True,
        "originating_f08_implementation_commit": F08_IMPL_COMMIT,
        "originating_f08_report_commit": F08_REPORT_COMMIT,
    }


def write_fast_plastic_status(path: Path | None = None) -> dict[str, Any]:
    payload = fast_plastic_complementary_lane()
    target = path or (correction_dir() / "fast_plastic_complementary_lane.json")
    write_json(target, payload)
    return payload


def copy_unresolved_governance_requirement() -> dict[str, Any]:
    src = f06_governance_blocker_path()
    dst = correction_dir() / "unresolved_governance_requirement.json"
    shutil.copy2(src, dst)
    digest = sha256_file(dst)
    if digest != F06_GOVERNANCE_BLOCKER_SHA256:
        raise InvalidConfigError("copied governance blocker hash drifted")
    payload = json.loads(dst.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise InvalidConfigError("copied governance blocker must be a mapping")
    return payload


def f09_may_treat_f_as_active(config_path: Path | None = None) -> bool:
    """Registered F08 fallback excludes F from F09 source selection."""
    cfg = load_f08_fallback_config(config_path or fallback_config_path())
    return bool(
        cfg.chassis.flags.enable_F
        or cfg.handoff.f_earned
        or cfg.handoff.f_active
        or cfg.chassis.flags.enable_joint_arbitration
    )


def apply_f08_c01_billing(ledger: ResourceLedger) -> dict[str, Any]:
    """Add +$5.52 idle/mixed reconciliation. Accelerator-active hours unchanged."""
    hours_before = ledger.state.cumulative_accelerator_hours
    rental_before = ledger.state.cumulative_rental_usd
    quote = load_provider_quote()
    already = any(
        e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and abs(float(e.get("charged_usd", 0.0)) - F08_C01_DELTA_USD) < 1e-9
        and e.get("work_package") == "F08"
        for e in ledger.state.entries
    )
    if not already:
        ledger.record(
            accounting_spend_entry(
                work_package="F08",
                description=(
                    "RunPod Pod allocation spend observed by user after F08 and an overnight "
                    f"allocated-Pod interval = ${F08_C01_CUMULATIVE_USD:.2f} cumulative "
                    f"(prior F08 scientific-run reconciliation ${F08_PRIOR_CUMULATIVE_USD:.2f}; "
                    f"delta +${F08_C01_DELTA_USD:.2f}). "
                    "This $5.52 is not assigned to the F08 scientific run. It may include F08 "
                    "execution, model loading, tests, environment time, review/setup time, idle "
                    "Pod allocation, and surrounding verification. The exact split is unknown. "
                    "Accelerator-active hours are preserved separately. Stage D cumulative "
                    "rental ceiling $150 remains authorized; $200 hard stop unchanged."
                ),
                provider=quote.name,
                gpu_name=quote.gpu_name,
                quoted_usd_per_hour=quote.quoted_usd_per_hour,
                charged_usd=F08_C01_DELTA_USD,
                stage_d_authorization=True,
                review_authorization=False,
            )
        )
    hours_after = ledger.state.cumulative_accelerator_hours
    rental_after = ledger.state.cumulative_rental_usd
    if abs(hours_after - hours_before) > 1e-12:
        raise InvalidConfigError(
            "F08-C01 accounting correction must not change accelerator-active hours"
        )
    expected = rental_before + (0.0 if already else F08_C01_DELTA_USD)
    if abs(rental_after - expected) > 1e-9:
        raise InvalidConfigError(f"cumulative_rental_usd {rental_after} != expected {expected}")
    if abs(rental_after - F08_C01_CUMULATIVE_USD) > 1e-9 and not already:
        raise InvalidConfigError(
            f"cumulative_rental_usd {rental_after} != {F08_C01_CUMULATIVE_USD} "
            f"(prior was {rental_before}; expected prior {F08_PRIOR_CUMULATIVE_USD})"
        )
    payload = ledger.as_dict()
    if payload["stage_d_authorized"] is not True:
        raise InvalidConfigError("Stage D authorization must remain true")
    return {
        "already_applied": already,
        "cumulative_rental_usd_before": rental_before,
        "cumulative_rental_usd_after": rental_after,
        "cumulative_accelerator_hours": hours_after,
        "stage_d_authorized": payload["stage_d_authorized"],
        "review_authorized": payload["review_authorized"],
        "stage_d_ceiling_usd": payload["stage_d_ceiling_usd"],
        "remaining_stage_d_usd": payload["remaining_stage_d_usd"],
        "remaining_to_hard_stop_usd": payload["remaining_to_hard_stop_usd"],
        "hard_stop_usd": HARD_STOP_USD,
        "stage_d_ceiling_usd_expected": STAGE_D_USD,
        "provider": quote.name,
        "gpu_name": quote.gpu_name,
        "quoted_usd_per_hour": quote.quoted_usd_per_hour,
        "reconciliation_delta_usd": F08_C01_DELTA_USD,
        "accelerator_hours_delta": 0.0,
    }


def _assert_no_forbidden_static(modules: Path) -> None:
    for name in FORBIDDEN_STATIC:
        if (modules / name).is_file():
            raise InvalidConfigError(f"fallback static_modules must not contain {name}")
    if any(modules.glob("*r_stateless*")):
        raise InvalidConfigError("fallback static_modules must not contain R weights")
    if any(modules.glob("*admission_learned*")) or any(modules.glob("*retention_learned*")):
        raise InvalidConfigError("fallback static_modules must not contain unearned F07 weights")


def write_fallback_checkpoint() -> dict[str, Any]:
    src = f06_fallback_checkpoint_dir()
    dst = fallback_checkpoint_dir()
    src_canonical = src / "canonical_state"
    src_modules = src / "static_modules"
    if not (src_canonical / "tensors.safetensors").is_file():
        raise InvalidConfigError(f"missing F06 fallback canonical state at {src_canonical}")
    dst_canonical = dst / "canonical_state"
    dst_modules = dst / "static_modules"
    dst_canonical.mkdir(parents=True, exist_ok=True)
    dst_modules.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_canonical / "state.json", dst_canonical / "state.json")
    shutil.copy2(src_canonical / "tensors.safetensors", dst_canonical / "tensors.safetensors")
    for name in STATIC_MODULE_NAMES:
        shutil.copy2(src_modules / name, dst_modules / name)
    for name in FORBIDDEN_STATIC:
        forbidden = dst_modules / name
        if forbidden.is_file():
            forbidden.unlink()
    _assert_no_forbidden_static(dst_modules)

    state = load_state(dst_canonical)
    if state.E is None or state.S is None:
        raise InvalidConfigError("fallback canonical state missing E or S")
    if state.F is not None:
        raise InvalidConfigError("fallback canonical state must not contain F")
    if state.R_state is not None:
        raise InvalidConfigError("fallback canonical state must not contain R_state")
    for field in F_TRAJECTORY_FIELDS:
        if any(key.endswith(field) for key in state.tensor_map()):
            raise InvalidConfigError(f"fallback canonical state contains F field {field}")
    census = census_state(state, snapshot_dir=dst_canonical)
    if census.total_logical_bytes != 262528:
        raise InvalidConfigError(f"fallback logical bytes {census.total_logical_bytes} != 262528")
    if census.logical_bytes_by_class.get("F", 0) != 0:
        raise InvalidConfigError("fallback F logical bytes must be 0")
    if hash_state(state) != F05_HANDOFF_STATE_HASH:
        raise InvalidConfigError("fallback canonical state hash drifted from F05_E_Cpsi_S_v1")
    if hash_tensor("S.hidden", state.S.hidden) != F05_S_HASH:
        raise InvalidConfigError("fallback S.hidden hash drifted from F05_E_Cpsi_S_v1")

    f06_meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    fallback_yaml = fallback_config_path()
    repair = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    metadata = {
        "checkpoint_name": CHECKPOINT_NAME,
        "work_package": "F08-C01",
        "model_id": QWEN3_PIN_MODEL_ID,
        "revision": QWEN3_PIN_REVISION,
        "frozen_reader": "gated_residual+cosine_top1_v1",
        "reader_parameter_count": 0,
        "inherited_from": "F06_fallback_E_Cpsi_S_v1",
        "not_a_new_learned_trajectory": True,
        "selected_policy": "always_use_e",
        "selected_capacity_policy": "recency",
        "r_earned": False,
        "r_active": False,
        "f_earned": False,
        "f_active": False,
        "enable_trust_gate": False,
        "enable_F": False,
        "enable_joint_arbitration": False,
        "R_state": "absent",
        "F": "OFF",
        "enable_context_gate": False,
        "P_sep": "OFF",
        "E": "qualified F03/F04 lineage",
        "Cpsi": "promoted F04 mechanism",
        "S": "qualified F05 GDN2 context state",
        "R": "evaluated in F06; NOT EARNED; disabled",
        "admission_retention": (
            "F07 recency policy over the qualified 32-slot E bank; "
            "learned admission/retention NOT ACTIVE"
        ),
        "recency_capacity_slots": 32,
        "f07_pressure_capacity_slots": 4,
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
        "f_snapshots_research_evidence_only": True,
        "failed_f_not_an_active_module": True,
        "r_stateless_not_an_active_module": True,
        "learned_admission_retention_not_an_active_module": True,
        "f08_scientific_manifest_sha256": sha256_file(artifacts_dir() / "F08" / "manifest.json"),
        "f06_fallback_handoff_sha256": sha256_file(
            repo_root() / "configs" / "resa_full" / "f06_fallback_handoff.yaml"
        ),
        "fallback_handoff_config_sha256": sha256_file(fallback_yaml),
        "f02_r01_reader_config_sha256": sha256_file(repair),
        "originating_f08_implementation_commit": F08_IMPL_COMMIT,
        "originating_f08_report_commit": F08_REPORT_COMMIT,
        "originating_f06_implementation_commit": f06_meta.get(
            "originating_f06_implementation_commit"
        ),
        "unresolved_governance_requirement": (
            "artifacts/resa_full/F06_external_review_correction_001/"
            "unresolved_governance_requirement.json"
        ),
        "fast_plastic_complementary_lane": (
            "artifacts/resa_full/F08_external_review_correction_001/"
            "fast_plastic_complementary_lane.json"
        ),
        "scientific_use_cache": False,
        "not_a_new_f08_qualification": True,
        "do_not_implement": "P-F09",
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
        work_package="F08-C01",
        checkpoint=CHECKPOINT_NAME,
        selected_policy="always_use_e",
        selected_capacity_policy="recency",
        r_earned=False,
        r_active=False,
        f_earned=False,
        f_active=False,
        enable_F=False,
        originating_f08_implementation_commit=F08_IMPL_COMMIT,
        originating_f08_report_commit=F08_REPORT_COMMIT,
        not_a_new_f08_qualification=True,
    )
    shutil.copy2(dst / "manifest.json", correction_dir() / "checkpoint_manifest.json")
    shutil.copy2(dst / "metadata.json", correction_dir() / "checkpoint_metadata.json")
    if metadata["f08_scientific_manifest_sha256"] != F08_SCIENTIFIC_MANIFEST_SHA256:
        raise InvalidConfigError("F08 scientific manifest hash drifted")
    if metadata["f06_fallback_handoff_sha256"] != F06_FALLBACK_HANDOFF_SHA256:
        raise InvalidConfigError("F06 fallback handoff yaml mutated")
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


def load_f08_fallback_chassis(config_path: Path, ckpt: Path) -> IntegratedChassis:
    cfg = load_f08_fallback_config(config_path)
    decoder = build_decoder(cfg.chassis.backbone)
    state = load_state(ckpt / "canonical_state")
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
        state=state,
    )
    cap = int(cfg.chassis.episodic.n_slots)
    chassis.capacity_slots = cap
    chassis.admission = AlwaysWriteAdmission()
    chassis.retention = RecencyRetention(capacity_slots=cap)
    if not isinstance(chassis.governance, AlwaysUseEGovernance):
        raise InvalidConfigError("fallback chassis must instantiate AlwaysUseEGovernance")
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("fallback chassis loaded learned R")
    if isinstance(chassis.fast_plastic, MoNeDeltaFastPlastic):
        raise InvalidConfigError("fallback chassis must not instantiate MoNeDeltaFastPlastic")
    if not isinstance(chassis.fast_plastic, NoOpFastPlastic):
        raise InvalidConfigError("fallback chassis must instantiate NoOpFastPlastic")
    if isinstance(chassis.admission, LearnedAdmission) or isinstance(
        chassis.retention, LearnedRetention
    ):
        raise InvalidConfigError("fallback chassis loaded unearned F07 learned weights")
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("fallback chassis missing IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("fallback chassis missing LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("fallback chassis missing GDN2ContextState")
    modules = ckpt / "static_modules"
    _assert_no_forbidden_static(modules)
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
    cfg = load_f08_fallback_config(fallback_config_path())
    flags = chassis.config.flags
    if flags.enable_trust_gate:
        raise InvalidConfigError("fallback runtime enable_trust_gate must be false")
    if flags.enable_context_gate or flags.enable_F or flags.enable_joint_arbitration:
        raise InvalidConfigError("fallback runtime must keep context gate, F, and joint OFF")
    if not (flags.enable_E and flags.enable_Cpsi and flags.enable_S):
        raise InvalidConfigError("fallback runtime requires E, Cpsi, and S ON")
    if chassis.state.F is not None:
        raise InvalidConfigError("fallback runtime F trajectory state must be absent")
    if chassis.state.R_state is not None:
        raise InvalidConfigError("fallback runtime R_state must be absent")
    if isinstance(chassis.fast_plastic, MoNeDeltaFastPlastic):
        raise InvalidConfigError("fallback runtime created F machinery")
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
        "enable_joint_arbitration": flags.enable_joint_arbitration,
        "r_earned": cfg.handoff.r_earned,
        "r_active": cfg.handoff.r_active,
        "f_earned": cfg.handoff.f_earned,
        "f_active": cfg.handoff.f_active,
        "selected_reader_policy": cfg.handoff.selected_policy,
        "selected_capacity_policy": cfg.handoff.selected_capacity_policy,
        "governance_class": type(chassis.governance).__name__,
        "fast_plastic_class": type(chassis.fast_plastic).__name__,
        "admission_class": type(chassis.admission).__name__,
        "retention_class": type(chassis.retention).__name__,
        "recency_capacity_slots": int(getattr(chassis.retention, "capacity_slots", 0)),
        "r_weights_loaded": False,
        "f_runtime_created": False,
        "learned_admission_retention_loaded": False,
        "f_state_present": chassis.state.F is not None,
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
        "f09_may_treat_f_as_active": f09_may_treat_f_as_active(),
    }


def run_f08_external_review_correction(*, persist_ledger: bool = True) -> dict[str, Any]:
    out = correction_dir()
    out.mkdir(parents=True, exist_ok=True)
    (artifacts_dir() / "checkpoints").mkdir(parents=True, exist_ok=True)
    historical = verify_historical_f08_hashes()
    snapshots = verify_historical_f08_snapshots()
    report_sha = verify_f08_report_unchanged()
    blocker_sha = verify_f06_governance_blocker_unchanged()
    write_json(out / "historical_f08_hashes.json", historical)
    write_json(out / "historical_f08_snapshots.json", snapshots)

    ledger_path = artifacts_dir() / "resource_ledger.json"
    pre_path = out / "resource_ledger_pre_correction.json"
    if not pre_path.is_file():
        shutil.copy2(ledger_path, pre_path)

    f_status = write_fast_plastic_status()
    blocker = copy_unresolved_governance_requirement()
    ledger = ResourceLedger(ledger_path)
    billing = apply_f08_c01_billing(ledger)
    write_json(out / "billing.json", billing)

    ckpt_info = write_fallback_checkpoint()
    t0 = time.perf_counter()
    chassis = load_f08_fallback_chassis(fallback_config_path(), fallback_checkpoint_dir())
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
            "F08 fallback handoff verification" in str(e.get("description", ""))
            for e in live.state.entries
        )
        if not already_handoff:
            live.record(
                scientific_spend_entry(
                    quote,
                    work_package="F08",
                    description=(
                        "F08 fallback handoff verification (not a new F08 qualification; "
                        "F08 functional tasks not rerun). charged_usd left pending "
                        "user-observed RunPod billing after the $13.85 F08-C01 reconciliation; "
                        "not estimated from accelerator-active seconds."
                    ),
                    accelerator_hours=wall / 3600.0,
                    peak_vram_bytes=peak,
                    charged_usd=0.0,
                    charged_usd_status=CHARGED_STATUS_PENDING,
                )
            )

    verify_historical_f08_hashes()
    verify_historical_f08_snapshots()
    verify_f08_report_unchanged()
    verify_f06_governance_blocker_unchanged()
    restore_ok = bool(
        runtime.get("enable_E")
        and runtime.get("enable_Cpsi")
        and runtime.get("enable_S")
        and runtime.get("enable_trust_gate") is False
        and runtime.get("r_earned") is False
        and runtime.get("r_active") is False
        and runtime.get("f_earned") is False
        and runtime.get("f_active") is False
        and runtime.get("enable_F") is False
        and runtime.get("enable_joint_arbitration") is False
        and runtime.get("selected_reader_policy") == "always_use_e"
        and runtime.get("selected_capacity_policy") == "recency"
        and runtime.get("governance_class") == "AlwaysUseEGovernance"
        and runtime.get("fast_plastic_class") == "NoOpFastPlastic"
        and runtime.get("admission_class") == "AlwaysWriteAdmission"
        and runtime.get("retention_class") == "RecencyRetention"
        and runtime.get("recency_capacity_slots") == 32
        and runtime.get("r_weights_loaded") is False
        and runtime.get("f_runtime_created") is False
        and runtime.get("learned_admission_retention_loaded") is False
        and runtime.get("f_state_present") is False
        and runtime.get("r_state_present") is False
        and runtime.get("canonical_state_hash") == F05_HANDOFF_STATE_HASH
        and runtime.get("canonical_s_hash") == F05_S_HASH
        and runtime.get("hidden_carriers") == []
        and runtime.get("scientific_use_cache") is False
        and runtime.get("s_readout_canary", {}).get("passed")
        and runtime.get("f03_regression", {}).get("passed")
        and runtime.get("oracle_canary", {}).get("passed")
        and runtime.get("p_sep_enabled") is False
        and runtime.get("f09_may_treat_f_as_active") is False
        and f_status["release_candidate_blocker"] is False
        and blocker["release_candidate_blocker"] is True
    )
    summary = {
        "status": "APPLIED" if restore_ok else "FAIL",
        "work_package": "F08-C01",
        "f08_implementation_complete": True,
        "f_complete_carrier_mechanics": "PASS",
        "f_fresh_process_restore": "PASS",
        "f_continuation_equivalence": "PASS",
        "f_state_only_memory_utility": "FAIL",
        "f_complementary_utility": "FAIL",
        "f_donor_sensitive_causal_utility": "FAIL",
        "f_qualification": "FAIL / NOT EARNED",
        "downstream_f": "DISABLED",
        "engineering_continuation": "ALLOWED",
        "do_not_implement": "P-F09",
        "historical_f08_hashes": historical,
        "historical_f08_snapshots": snapshots,
        "historical_f08_report_sha256": report_sha,
        "f06_governance_blocker_sha256": blocker_sha,
        "billing": billing,
        "fast_plastic_complementary_lane": f_status,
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
        "originating_f08_implementation_commit": F08_IMPL_COMMIT,
        "originating_f08_report_commit": F08_REPORT_COMMIT,
        "claim_scope": {
            "supported": [
                "mone_delta_v1 has a completely censused 1544-byte trajectory state",
                "all four registered fields are required for equivalent continuation",
                "fresh-process restore reproduces immediate read and next state update",
                "F machinery can therefore be isolated as a clean dynamical carrier",
                "this carrier did not provide useful memory in the registered F08 tasks",
            ],
            "not_supported": [
                "F one-shot memory",
                "F diffuse-history utility",
                "F multi-query reuse utility",
                "F donor-sensitive behavioral memory",
                "F complementarity with E",
                "episode addressability in F",
                "qualified MoNe memory",
                "activation of F in later phases",
            ],
        },
        "scientific_interpretation": (
            "persistence alone is insufficient to qualify functional memory"
        ),
    }
    write_json(out / "summary.json", summary)
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "resource_ledger_pre_correction.json",
            "historical_f08_hashes.json",
            "historical_f08_snapshots.json",
            "billing.json",
            "fast_plastic_complementary_lane.json",
            "unresolved_governance_requirement.json",
            "checkpoint_manifest.json",
            "checkpoint_metadata.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package="F08-C01", status=summary["status"])
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full correct-f08-handoff")
    parser.add_argument("--no-ledger", action="store_true")
    args = parser.parse_args(argv or [])
    summary = run_f08_external_review_correction(persist_ledger=not args.no_ledger)
    print(json.dumps({"ok": summary["status"] == "APPLIED", "status": summary["status"]}))
    return 0 if summary["status"] == "APPLIED" else 1
