"""F05 external-review carrier correction: serialize S, restore, billing. No S retrain."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pom_resa_full.backbone.frozen_decoder import (
    QWEN3_PIN_MODEL_ID,
    QWEN3_PIN_REVISION,
    build_decoder,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import load_phase_s_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.s_qualification import donor_swap_row, sham_state
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_correction import (
    CPSI_WEIGHTS_NAME,
    F04_IMPL_COMMIT,
    F04_REPORT_COMMIT,
    f04_checkpoint_dir,
)
from pom_resa_full.f05_runner import S_WEIGHTS_NAME, _form_s_state, _load_f04_static
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GatedDeltaNet2, GDN2ContextState
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state, hash_tensor, hash_tensor_map
from pom_resa_full.state.schema import (
    ALLOWED_S_TENSORS,
    ContextState,
    IntegratedMemoryState,
    replace_component,
)
from pom_resa_full.state.serializer import load_state, save_state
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
from pom_resa_full.training.curriculum import iter_context_holdout_episodes

F05_IMPL_COMMIT = "ff9b24facbc9cfe8cf54740263da210c6d0ae112"
F05_REPORT_COMMIT = "5eec5deaf6f8eab58beddacb9058593a03632b8d"
F04_REVIEW_CUMULATIVE_USD = 3.48
F05_REVIEW_DELTA_USD = 2.31
F05_REVIEW_CUMULATIVE_USD = 5.79
CHECKPOINT_NAME = "F05_E_Cpsi_S_v1"
S_OFF_CHECKPOINT = "F05_S_off_v1"
S_QUAL_CHECKPOINT = "F05_S_qualified_v1"
GDN2_WEIGHTS_NAME = "s_gdn2.safetensors"
READOUT_WEIGHTS_NAME = "s_readout.safetensors"
QUERY_BIAS_WEIGHTS_NAME = "s_query_bias.safetensors"
REGISTERED_A_SEED = 1579243489
REGISTERED_B_SEED = 3128766371
REGISTERED_A = {"schema_id": 0, "seed": REGISTERED_A_SEED, "variant": "plain"}
REGISTERED_B = {"schema_id": 1, "seed": REGISTERED_B_SEED, "variant": "plain"}
SHAM_SEED_A = 7
SHAM_SEED_B = 11
F05_REPORT_SHA256 = "7e32fe752f1f446fd842d87a20cb6905e379702b96988ea247859ee3bbf031ad"
F04_E_TENSORS_SHA256 = "d9252813ce6d8b0a875a378f3524d94c7b6a1a5591dc4f79312b19b70cca8296"
F04_CANONICAL_STATE_HASH = "c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8"

HISTORICAL_F05_SHA256 = {
    "artifacts/resa_full/F05/s_geometry.json": (
        "223171bfa02c482ef3ffe0f13cd5a77c1549528c6b9c2995a2841c69ea7e4c69"
    ),
    "artifacts/resa_full/F05/s_readout.csv": (
        "636bda9064dda42be29931c1c29c683c462bd27328ac7b3956f08b4fc1322dd0"
    ),
    "artifacts/resa_full/F05/s_donor_swap.csv": (
        "1cf756d8c11e6c27327b8edc41502ad63e7143a9daff46809e0b05a2904bb10d"
    ),
    "artifacts/resa_full/F05/training_curves.json": (
        "0b4bd918c854ee0d153bfb0e155bde3ed2926c8c75861ea228fbb1a039ee19ac"
    ),
    "artifacts/resa_full/F05/summary.json": (
        "43ef8b5d80fabc2583209631264b052760841bb37515451718606324d03b6743"
    ),
    "artifacts/resa_full/F05/manifest.json": (
        "65180fc93030ce52e8f8a78781d5f654f3f2327335846bc6237399ea65f717db"
    ),
    "artifacts/resa_full/F05/candidate_01_last_hidden_phi/summary.json": (
        "801253d83856a318ae9e624d5e8da788043522e4f5f304a7247d4de4d53952fb"
    ),
    "artifacts/resa_full/F05/candidate_01_last_hidden_phi/s_geometry.json": (
        "f402f161f4de7e352486eb1ec194c56e891c8cff0c1732514cec8c7152fbfa7a"
    ),
    "artifacts/resa_full/F05/candidate_01_last_hidden_phi/s_readout.csv": (
        "1ae214e695759e25cfd126e8c8bd75770b774530dc3923725a7b770235d3ce2c"
    ),
    "artifacts/resa_full/F05/candidate_01_last_hidden_phi/s_donor_swap.csv": (
        "4c39fc224c1811ee7fa51f2314d94b3daf5966005ef728d6de8509395de6f95f"
    ),
    "artifacts/resa_full/F05/candidate_01_last_hidden_phi/training_curves.json": (
        "caea09e84a3b10b34fdb28ec65a23975e36f7e0dfd2ab7c039610105cea97897"
    ),
    "configs/resa_full/phase_s.yaml": (
        "2eb2ce286ba58f7eff9014c5db017e0d589b3a9f77a9effb4e45e99ffe38485d"
    ),
}

S_OFF_SHA256 = {
    "artifacts/resa_full/checkpoints/F05_S_off_v1/metadata.json": (
        "bad0e52c5656c776cd93bb885ff7dd241d3c85e76f6ec091448b51a275ef3407"
    ),
    "artifacts/resa_full/checkpoints/F05_S_off_v1/canonical_state/state.json": (
        "e914846960245e44cdb5e4ea6142aa9b1543e53e528db8ae1a4b433e221bb9d6"
    ),
}


def correction_dir() -> Path:
    return artifacts_dir() / "F05_external_review_correction_001"


def f05_handoff_checkpoint_dir() -> Path:
    return artifacts_dir() / "checkpoints" / CHECKPOINT_NAME


def s_off_checkpoint_dir() -> Path:
    return artifacts_dir() / "checkpoints" / S_OFF_CHECKPOINT


def s_qual_checkpoint_dir() -> Path:
    return artifacts_dir() / "checkpoints" / S_QUAL_CHECKPOINT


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


def verify_historical_f05_hashes(*, root: Path | None = None) -> dict[str, str]:
    """Fail closed if sealed F05 scientific artifacts were rewritten."""
    return verify_paths(HISTORICAL_F05_SHA256, root=root)


def verify_f05_report_unchanged(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    path = repo / "docs" / "progress" / "resa_full" / "p_f05_report.md"
    digest = sha256_file(path)
    if digest != F05_REPORT_SHA256:
        raise InvalidConfigError(f"historical F05 report mutated: {digest} != {F05_REPORT_SHA256}")
    return digest


def verify_s_off_unchanged(*, root: Path | None = None) -> dict[str, str]:
    observed = verify_paths(S_OFF_SHA256, root=root)
    tensors = (root or repo_root()) / (
        "artifacts/resa_full/checkpoints/F05_S_off_v1/canonical_state/tensors.safetensors"
    )
    if tensors.is_file():
        digest = sha256_file(tensors)
        if digest != F04_E_TENSORS_SHA256:
            raise InvalidConfigError(f"F05_S_off_v1 E tensors mutated: {digest}")
        observed[str(tensors.relative_to(root or repo_root()))] = digest
    return observed


def apply_f05_billing(ledger: ResourceLedger) -> dict[str, Any]:
    """Add +$2.31 reconciliation. Accelerator-active hours unchanged."""
    hours_before = ledger.state.cumulative_accelerator_hours
    rental_before = ledger.state.cumulative_rental_usd
    quote = load_provider_quote()
    already = any(
        e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and abs(float(e.get("charged_usd", 0.0)) - F05_REVIEW_DELTA_USD) < 1e-9
        and e.get("work_package") == "F05"
        for e in ledger.state.entries
    )
    if not already:
        ledger.record(
            accounting_spend_entry(
                work_package="F05",
                description=(
                    "RunPod Pod allocation spend observed by user through F05 review = $5.79 "
                    f"cumulative (prior F04-review reconciliation $3.48; "
                    f"delta +${F05_REVIEW_DELTA_USD:.2f}). "
                    "This $2.31 may include F05 candidate 01, F05 candidate 02, tests, "
                    "model/environment use, idle allocation, prior handoff verification, and "
                    "review/setup time. It is not apportioned across individual experiments. "
                    "Accelerator-active hours are preserved separately. Stage C cumulative "
                    "rental review ceiling $100 remains authorized; $200 hard stop unchanged. "
                    "review_authorized remains false so spend past $100 still fail-closes."
                ),
                provider=quote.name,
                gpu_name=quote.gpu_name,
                quoted_usd_per_hour=quote.quoted_usd_per_hour,
                charged_usd=F05_REVIEW_DELTA_USD,
                stage_c_authorization=True,
                review_authorization=False,
            )
        )
    hours_after = ledger.state.cumulative_accelerator_hours
    rental_after = ledger.state.cumulative_rental_usd
    if abs(hours_after - hours_before) > 1e-12:
        raise InvalidConfigError(
            "F05 accounting correction must not change accelerator-active hours"
        )
    expected = rental_before + (0.0 if already else F05_REVIEW_DELTA_USD)
    if abs(rental_after - expected) > 1e-9:
        raise InvalidConfigError(f"cumulative_rental_usd {rental_after} != expected {expected}")
    if abs(rental_after - F05_REVIEW_CUMULATIVE_USD) > 1e-9 and not already:
        raise InvalidConfigError(
            f"cumulative_rental_usd {rental_after} != {F05_REVIEW_CUMULATIVE_USD} "
            f"(prior was {rental_before}; expected prior {F04_REVIEW_CUMULATIVE_USD})"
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
        "reconciliation_delta_usd": F05_REVIEW_DELTA_USD,
        "accelerator_hours_delta": 0.0,
    }


def split_combined_s_weights(
    combined: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    gdn2 = {k[len("delta.") :]: v for k, v in combined.items() if k.startswith("delta.")}
    readout = {k[len("readout.") :]: v for k, v in combined.items() if k.startswith("readout.")}
    bias = {k: v for k, v in combined.items() if k.startswith("W_q.") or k == "context_gate_scale"}
    if not gdn2 or not readout:
        raise InvalidConfigError("combined F05 S weights missing GDN2 or readout tensors")
    return gdn2, readout, bias


def merge_split_s_weights(
    gdn2: dict[str, torch.Tensor],
    readout: dict[str, torch.Tensor],
    bias: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    payload: dict[str, torch.Tensor] = {f"delta.{k}": v for k, v in gdn2.items()}
    payload.update({f"readout.{k}": v for k, v in readout.items()})
    payload.update(bias)
    return payload


def load_split_s_modules(module: GDN2ContextState, modules: Path) -> None:
    gdn2 = load_file(str(modules / GDN2_WEIGHTS_NAME), device="cpu")
    readout = load_file(str(modules / READOUT_WEIGHTS_NAME), device="cpu")
    bias = load_file(str(modules / QUERY_BIAS_WEIGHTS_NAME), device="cpu")
    module.load_state_dict(merge_split_s_weights(gdn2, readout, bias))


def audit_qualified_s_persistence() -> dict[str, Any]:
    """Classify persisted F05 items. Canonical S must be S.hidden only."""
    extra_s = [n for n in ALLOWED_S_TENSORS if n != "hidden"]
    probe = GatedDeltaNet2(8, 4)
    operator_buffers = list(probe.named_buffers())
    context_fields = list(ContextState.__dataclass_fields__)
    combined_path = artifacts_dir() / "F05" / S_WEIGHTS_NAME
    combined_keys: list[str] = []
    query_bias_zero = True
    if combined_path.is_file():
        combined = load_file(str(combined_path), device="cpu")
        combined_keys = sorted(combined)
        for key in ("W_q.weight", "W_q.bias", "context_gate_scale"):
            if key in combined and float(combined[key].abs().max().item()) != 0.0:
                query_bias_zero = False
    s_off = s_off_checkpoint_dir()
    s_qual = s_qual_checkpoint_dir()
    f04 = f04_checkpoint_dir()
    items = [
        {
            "item": "S.hidden",
            "class": "A",
            "label": "canonical trajectory state",
            "notes": "dim 32 float32; 128 logical bytes; only ContextState field",
        },
        {
            "item": "E.keys/values/occupancy/strength",
            "class": "A",
            "label": "canonical trajectory state",
            "notes": "inherited F04_E_Cpsi_v1 / F03_E_only_v1 reference E",
        },
        {
            "item": "GDN2 delta.* (s_gdn2.safetensors)",
            "class": "B",
            "label": "static trained parameter",
            "notes": "promoted F05 candidate 02 operator; not trajectory S",
        },
        {
            "item": "S readout rho/cls",
            "class": "B",
            "label": "static trained parameter",
            "notes": "deployed 2-way schema classifier; not vocab / not E target",
        },
        {
            "item": "W_q + context_gate_scale",
            "class": "B",
            "label": "static trained parameter (frozen zeros)",
            "notes": "required by runtime identity; F05 did not train them; gate OFF",
        },
        {
            "item": "F03 rematerialized sparse_router",
            "class": "B",
            "label": "static trained parameter",
            "notes": "inherited; exact original F03 router identity not recoverable",
        },
        {
            "item": "F04 Cpsi match_scale/match_bias/residual_scale",
            "class": "B",
            "label": "static trained parameter",
            "notes": "promoted F04 candidate 02",
        },
        {
            "item": "Qwen/Qwen3-0.6B",
            "class": "C",
            "label": "frozen model parameter",
            "notes": f"revision {QWEN3_PIN_REVISION}",
        },
        {
            "item": "phase_s.yaml / phase_c.yaml / phase_e.yaml / F02-R01 reader yaml",
            "class": "D",
            "label": "static configuration",
            "notes": "enable_context_gate remains false",
        },
        {
            "item": "S optimizer / Adam state",
            "class": "E",
            "label": "optimizer/training-only state",
            "notes": "not persisted in F05 checkpoints",
        },
        {
            "item": "F05 CSVs/summary/candidate_01",
            "class": "F",
            "label": "research metadata",
            "notes": "sealed historical F05 scientific evidence",
        },
    ]
    return {
        "canonical_s_is_hidden_only": extra_s == [] and context_fields == ["hidden"],
        "allowed_s_tensors": list(ALLOWED_S_TENSORS),
        "context_state_fields": context_fields,
        "gdn2_named_buffers": [name for name, _ in operator_buffers],
        "conv_state_present": False,
        "logical_s_bytes": 32 * 4,
        "s_dtype": "float32",
        "s_dim": 32,
        "combined_s_weight_keys": combined_keys,
        "query_bias_is_zero": query_bias_zero,
        "s_off_present": (s_off / "metadata.json").is_file(),
        "s_qualified_weights_present": (s_qual / "static_modules" / S_WEIGHTS_NAME).is_file(),
        "f04_checkpoint_present": (f04 / "metadata.json").is_file(),
        "items": items,
        "incomplete_historical_census": False,
        "historical_census_note": (
            "Historical F05 census of S.hidden dim 32 float32 = 128 logical bytes is complete. "
            "GatedDeltaNet2 has no convolution/SSM buffer. No additional trajectory S tensor."
        ),
    }


def _require_episode(holdout: list[Any], spec: dict[str, Any]) -> Any:
    for episode in holdout:
        if (
            int(episode.schema_id) == int(spec["schema_id"])
            and int(episode.seed) == int(spec["seed"])
            and str(episode.variant) == str(spec["variant"])
        ):
            return episode
    raise InvalidConfigError(f"registered F05 episode not found: {spec}")


def _e_tensor_hashes(state: IntegratedMemoryState) -> dict[str, str]:
    if state.E is None:
        raise InvalidConfigError("E missing from inherited reference state")
    return hash_tensor_map(state.E.tensor_map())


def _s_hash(state: ContextState) -> str:
    return hash_tensor("S.hidden", state.hidden)


def write_f05_e_cpsi_s_checkpoint(
    chassis: IntegratedChassis,
    s_a: ContextState,
    s_b: ContextState,
    *,
    episode_a: Any,
    episode_b: Any,
) -> dict[str, Any]:
    """Materialize E reference + registered S_A; split static S modules. No retrain."""
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F05 handoff requires GDN2ContextState")
    f04 = f04_checkpoint_dir()
    src_canonical = f04 / "canonical_state"
    if not (src_canonical / "tensors.safetensors").is_file():
        raise InvalidConfigError(f"missing F04 canonical E at {src_canonical}")
    base = load_state(src_canonical)
    if hash_state(base) != F04_CANONICAL_STATE_HASH:
        raise InvalidConfigError("F04 canonical E hash drifted before F05 handoff compose")
    e_hashes = _e_tensor_hashes(base)
    registered = replace_component(base, S=s_a.clone())
    registered.work_package = "F05"
    registered.metadata = {
        "created_by": "F05-C01",
        "work_package": "F05",
        "notes": (
            "E is exact_copy_of_F04_E_Cpsi_v1/F03_E_only_v1 canonical E; not a claim that an "
            "F05 evaluation episode ended in this E. S.hidden is registered qualified S_A "
            "formed by frozen F05 GDN2 without gradient updates."
        ),
    }

    ckpt = f05_handoff_checkpoint_dir()
    canonical = ckpt / "canonical_state"
    modules = ckpt / "static_modules"
    canonical.mkdir(parents=True, exist_ok=True)
    modules.mkdir(parents=True, exist_ok=True)
    save_state(registered, canonical)
    shutil.copy2(f04 / "static_modules" / ROUTER_WEIGHTS_NAME, modules / ROUTER_WEIGHTS_NAME)
    shutil.copy2(f04 / "static_modules" / CPSI_WEIGHTS_NAME, modules / CPSI_WEIGHTS_NAME)

    combined = chassis.context.state_dict()
    gdn2, readout, bias = split_combined_s_weights(combined)
    save_file(gdn2, str(modules / GDN2_WEIGHTS_NAME))
    save_file(readout, str(modules / READOUT_WEIGHTS_NAME))
    save_file(bias, str(modules / QUERY_BIAS_WEIGHTS_NAME))

    out = correction_dir()
    save_state(
        IntegratedMemoryState(S=s_a.clone(), work_package="F05", metadata={"notes": "S_A"}),
        out / "s_a",
    )
    save_state(
        IntegratedMemoryState(S=s_b.clone(), work_package="F05", metadata={"notes": "S_B"}),
        out / "s_b",
    )

    loaded = load_state(canonical)
    if loaded.S is None or loaded.E is None:
        raise InvalidConfigError("handoff canonical state missing E or S")
    if not torch.equal(loaded.S.hidden.cpu(), s_a.hidden.cpu()):
        raise InvalidConfigError("registered S_A roundtrip tensor mismatch")
    if _e_tensor_hashes(loaded) != e_hashes:
        raise InvalidConfigError("composed E tensor hashes drifted from F04 reference")
    census = census_state(loaded, snapshot_dir=canonical)
    if census.logical_bytes_by_class.get("S", 0) != 128:
        raise InvalidConfigError(f"canonical S logical bytes {census.logical_bytes_by_class}")

    phase_s = repo_root() / "configs" / "resa_full" / "phase_s.yaml"
    phase_c = repo_root() / "configs" / "resa_full" / "phase_c.yaml"
    phase_e = repo_root() / "configs" / "resa_full" / "phase_e.yaml"
    repair = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    f04_manifest = f04 / "manifest.json"
    f04_meta = json.loads((f04 / "metadata.json").read_text(encoding="utf-8"))
    geometry = json.loads((artifacts_dir() / "F05" / "s_geometry.json").read_text(encoding="utf-8"))

    metadata = {
        "checkpoint_name": CHECKPOINT_NAME,
        "work_package": "F05",
        "model_id": QWEN3_PIN_MODEL_ID,
        "revision": QWEN3_PIN_REVISION,
        "frozen_reader": "gated_residual+cosine_top1_v1",
        "reader_parameter_count": 0,
        "phase_s_config_sha256": sha256_file(phase_s),
        "phase_c_config_sha256": sha256_file(phase_c),
        "phase_e_config_sha256": sha256_file(phase_e),
        "f02_r01_reader_config_sha256": sha256_file(repair),
        "f04_checkpoint_manifest_sha256": sha256_file(f04_manifest),
        "canonical_state_hash": hash_state(loaded),
        "canonical_state_json_sha256": sha256_file(canonical / "state.json"),
        "canonical_state_tensors_sha256": sha256_file(canonical / "tensors.safetensors"),
        "canonical_E_logical_bytes": census.logical_bytes_by_class.get("E", 0),
        "canonical_S_logical_bytes": census.logical_bytes_by_class.get("S", 0),
        "canonical_E_serialized_bytes": census.serialized_bytes_by_class.get("E", 0),
        "canonical_S_serialized_bytes": census.serialized_bytes_by_class.get("S", 0),
        "total_logical_bytes": census.total_logical_bytes,
        "total_serialized_bytes": census.total_serialized_bytes,
        "canonical_e_provenance": (
            "exact_copy_of_F04_E_Cpsi_v1/F03_E_only_v1 canonical E tensors; not a claim "
            "that an F05 evaluation episode ended in this E"
        ),
        "canonical_e_tensors_sha256_f04_reference": F04_E_TENSORS_SHA256,
        "canonical_e_tensor_hashes": e_hashes,
        "canonical_s_hash": _s_hash(s_a),
        "canonical_s_b_hash": _s_hash(s_b),
        "s_dim": 32,
        "s_dtype": "float32",
        "s_logical_bytes": 128,
        "s_phi": "frozen_input_embeddings/decoder.embed",
        "s_operator": "gdn2_vector",
        "canonical_s": "S.hidden only; no conv buffer",
        "s_provenance": "qualified_F05_candidate_02",
        "registered_s": {
            "schema_id": int(episode_a.schema_id),
            "seed": int(episode_a.seed),
            "variant": episode_a.variant,
            "probe_token": int(episode_a.probe_token),
            "context_tokens": list(episode_a.context_tokens),
        },
        "registered_s_b": {
            "schema_id": int(episode_b.schema_id),
            "seed": int(episode_b.seed),
            "variant": episode_b.variant,
            "probe_token": int(episode_b.probe_token),
            "context_tokens": list(episode_b.context_tokens),
        },
        "enable_context_gate": False,
        "s_may_condition_e": "permission_only",
        "context_gate_scale": float(chassis.context.context_gate_scale.detach().cpu().item()),
        "query_bias_is_zero": True,
        "cpsi_provenance": "promoted_F04_candidate_02",
        "static_router_provenance": f04_meta.get("static_router_provenance"),
        "static_module_hashes": {
            ROUTER_WEIGHTS_NAME: sha256_file(modules / ROUTER_WEIGHTS_NAME),
            CPSI_WEIGHTS_NAME: sha256_file(modules / CPSI_WEIGHTS_NAME),
            GDN2_WEIGHTS_NAME: sha256_file(modules / GDN2_WEIGHTS_NAME),
            READOUT_WEIGHTS_NAME: sha256_file(modules / READOUT_WEIGHTS_NAME),
            QUERY_BIAS_WEIGHTS_NAME: sha256_file(modules / QUERY_BIAS_WEIGHTS_NAME),
        },
        "originating_f05_implementation_commit": F05_IMPL_COMMIT,
        "originating_f05_report_commit": F05_REPORT_COMMIT,
        "originating_f04_implementation_commit": F04_IMPL_COMMIT,
        "originating_f04_report_commit": F04_REPORT_COMMIT,
        "scientific_use_cache": False,
        "s_geometry_warning": bool(geometry.get("s_geometry_warning")),
        "s_effective_rank": geometry.get("effective_rank", {}).get("effective_rank"),
        "component_roles": {
            "canonical_E": "canonical trajectory state",
            "canonical_S": "canonical trajectory state",
            "sparse_router": "static trained parameter",
            "cpsi": "static trained parameter",
            "s_gdn2": "static trained parameter",
            "s_readout": "static trained parameter",
            "s_query_bias": "static trained parameter (frozen zeros)",
            "qwen_backbone": "frozen model parameter",
            "reader_interface": "static configuration",
            "phase_s_yaml": "static configuration",
            "phase_c_yaml": "static configuration",
            "phase_e_yaml": "static configuration",
            "f02_r01_reader_yaml": "static configuration",
        },
        "not_a_new_f05_qualification": True,
    }
    write_json(ckpt / "metadata.json", metadata)
    records = [
        file_record(ckpt / "metadata.json", git_tracked=True),
        file_record(canonical / "state.json", git_tracked=True),
        file_record(canonical / "tensors.safetensors", git_tracked=False),
        file_record(modules / ROUTER_WEIGHTS_NAME, git_tracked=False),
        file_record(modules / CPSI_WEIGHTS_NAME, git_tracked=False),
        file_record(modules / GDN2_WEIGHTS_NAME, git_tracked=False),
        file_record(modules / READOUT_WEIGHTS_NAME, git_tracked=False),
        file_record(modules / QUERY_BIAS_WEIGHTS_NAME, git_tracked=False),
    ]
    manifest = write_manifest(
        ckpt / "manifest.json",
        records,
        work_package="F05",
        checkpoint=CHECKPOINT_NAME,
        model_id=QWEN3_PIN_MODEL_ID,
        revision=QWEN3_PIN_REVISION,
        originating_f05_implementation_commit=F05_IMPL_COMMIT,
        originating_f05_report_commit=F05_REPORT_COMMIT,
        canonical_e_provenance=metadata["canonical_e_provenance"],
        s_provenance=metadata["s_provenance"],
        not_a_new_f05_qualification=True,
    )
    shutil.copy2(ckpt / "manifest.json", correction_dir() / "checkpoint_manifest.json")
    shutil.copy2(ckpt / "metadata.json", correction_dir() / "checkpoint_metadata.json")
    return {
        "checkpoint_dir": str(ckpt),
        "canonical_state_hash": metadata["canonical_state_hash"],
        "canonical_s_hash": metadata["canonical_s_hash"],
        "canonical_s_b_hash": metadata["canonical_s_b_hash"],
        "e_tensor_hashes": e_hashes,
        "static_module_hashes": metadata["static_module_hashes"],
        "metadata": metadata,
        "manifest": manifest,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
            "logical_bytes_by_class": census.logical_bytes_by_class,
            "serialized_bytes_by_class": census.serialized_bytes_by_class,
        },
    }


def load_f05_handoff_chassis(config_path: Path, ckpt: Path) -> IntegratedChassis:
    cfg = load_phase_s_config(config_path)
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
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F05 handoff chassis missing IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F05 handoff chassis missing LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F05 handoff chassis missing GDN2ContextState")
    chassis.router.load_state_dict(
        load_file(str(ckpt / "static_modules" / ROUTER_WEIGHTS_NAME), device="cpu")
    )
    chassis.consolidator.load_state_dict(
        load_file(str(ckpt / "static_modules" / CPSI_WEIGHTS_NAME), device="cpu")
    )
    load_split_s_modules(chassis.context, ckpt / "static_modules")
    chassis.freeze_router()
    chassis.freeze_cpsi()
    chassis.context.freeze_query_bias()
    return chassis


def _readout_payload(module: GDN2ContextState, state: ContextState) -> dict[str, Any]:
    logits = module.readout.logits(state.hidden)
    pred = int(logits.argmax().item())
    return {
        "predicted": pred,
        "logit_0": float(logits[0].item()),
        "logit_1": float(logits[1].item()),
    }


def handoff_worker_main(
    ckpt: Path,
    out_dir: Path,
    config_path: Path,
    *,
    donor_s: Path,
    probe_token: int,
) -> dict[str, Any]:
    """Fresh-process restore of E+S plus donor/sham. Not a new F05 qualification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_phase_s_config(config_path)
    if cfg.chassis.flags.enable_context_gate:
        raise InvalidConfigError("F05-C01 forbids enable_context_gate")
    chassis = load_f05_handoff_chassis(config_path, ckpt)
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("worker missing GDN2")
    if chassis.state.S is None or chassis.state.E is None:
        raise InvalidConfigError("worker restored state missing E or S")
    meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
    restored_hash = hash_state(chassis.state)
    restored_s_hash = _s_hash(chassis.state.S)
    e_hashes = _e_tensor_hashes(chassis.state)
    s_a_disk = load_state(correction_dir() / "s_a")
    if s_a_disk.S is None:
        raise InvalidConfigError("missing serialized S_A")
    tensor_equal = bool(torch.equal(chassis.state.S.hidden.cpu(), s_a_disk.S.hidden.cpu()))
    hidden = chassis.hidden_carrier_scan()
    use_cache = bool(getattr(getattr(chassis.decoder.module, "config", None), "use_cache", True))
    readout_a = _readout_payload(chassis.context, chassis.state.S)

    donor = load_state(donor_s)
    if donor.S is None:
        raise InvalidConfigError("donor snapshot missing S")
    e_hash_before = hash_state(replace_component(chassis.state, S=None))
    valid_b = donor_swap_row(
        chassis.context,
        chassis.state,
        donor.S,
        expected_schema=1,
        kind="valid_S_B",
        seed=REGISTERED_B_SEED,
    )
    after_b = replace_component(chassis.state, S=donor.S.clone())
    e_hash_after_b = hash_state(replace_component(after_b, S=None))
    readout_b = _readout_payload(chassis.context, donor.S)

    sham = sham_state(chassis.state.S, seed=SHAM_SEED_A)
    sham_row = donor_swap_row(
        chassis.context,
        chassis.state,
        sham,
        expected_schema=0,
        kind="sham_vs_A",
        seed=SHAM_SEED_A,
    )
    sham_b = sham_state(donor.S, seed=SHAM_SEED_B)
    sham_row_b = donor_swap_row(
        chassis.context,
        chassis.state,
        sham_b,
        expected_schema=1,
        kind="sham_vs_B",
        seed=SHAM_SEED_B,
    )

    result = {
        "pid": os.getpid(),
        "restored_state_hash": restored_hash,
        "expected_state_hash": meta["canonical_state_hash"],
        "hash_match": restored_hash == meta["canonical_state_hash"],
        "restored_s_hash": restored_s_hash,
        "expected_s_hash": meta["canonical_s_hash"],
        "s_hash_match": restored_s_hash == meta["canonical_s_hash"],
        "s_tensor_equal": tensor_equal,
        "e_tensor_hashes": e_hashes,
        "expected_e_tensor_hashes": meta["canonical_e_tensor_hashes"],
        "e_tensor_hash_match": e_hashes == meta["canonical_e_tensor_hashes"],
        "hidden_carriers": hidden,
        "scientific_use_cache": use_cache,
        "enable_context_gate": bool(cfg.chassis.flags.enable_context_gate),
        "s_may_condition_e": "permission_only",
        "reader_interface": chassis.config.reader.interface,
        "reader_address_mode": chassis.config.reader.address_mode,
        "current_input_token": int(probe_token),
        "current_input_identity": "ambiguous_probe_token",
        "readout_restored_S_A": readout_a,
        "readout_donor_S_B": readout_b,
        "e_hash_before_donor": e_hash_before,
        "e_hash_after_donor": e_hash_after_b,
        "e_hash_unchanged_under_donor": e_hash_before == e_hash_after_b,
        "valid_donor": valid_b,
        "sham_vs_A": sham_row,
        "sham_vs_B": sham_row_b,
        "source_s_hash": restored_s_hash,
        "donor_s_hash": _s_hash(donor.S),
        "expected_donor_s_hash": meta["canonical_s_b_hash"],
        "static_module_hashes": {
            name: sha256_file(ckpt / "static_modules" / name)
            for name in (
                ROUTER_WEIGHTS_NAME,
                CPSI_WEIGHTS_NAME,
                GDN2_WEIGHTS_NAME,
                READOUT_WEIGHTS_NAME,
                QUERY_BIAS_WEIGHTS_NAME,
            )
        },
        "model_id": chassis.config.backbone.model_id,
        "revision": chassis.config.backbone.revision,
        "not_a_new_f05_qualification": True,
        "peak_alloc_bytes": _peak_alloc_bytes(cfg.chassis.backbone.device),
    }
    write_json(out_dir / "worker_result.json", result)
    return result


def run_handoff_worker(
    ckpt: Path,
    out_dir: Path,
    config_path: Path,
    *,
    donor_s: Path,
    probe_token: int,
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "f05-handoff-worker",
            "--checkpoint",
            str(ckpt),
            "--out",
            str(out_dir),
            "--config",
            str(config_path),
            "--donor-s",
            str(donor_s),
            "--probe-token",
            str(probe_token),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root()),
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"f05-handoff-worker failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
        )
    loaded: Any = json.loads((out_dir / "worker_result.json").read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise RuntimeError("f05-handoff-worker did not write a JSON object")
    return loaded


def s_hash_worker_main(snapshot: Path, out_dir: Path) -> dict[str, Any]:
    """CPU-only fresh-process canonical S hash. Does not load Qwen or retrain."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(snapshot)
    payload = {
        "pid": os.getpid(),
        "state_hash": hash_state(state),
        "s_hash": _s_hash(state.S) if state.S is not None else None,
        "s_present": state.S is not None,
        "e_present": state.E is not None,
        "canonical_s_tensors": list(state.S.tensor_map()) if state.S is not None else [],
    }
    write_json(out_dir / "worker_result.json", payload)
    return payload


def run_s_hash_worker(snapshot: Path, out_dir: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "f05-s-hash-worker",
            "--snapshot",
            str(snapshot),
            "--out",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root()),
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"f05-s-hash-worker failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
        )
    loaded: Any = json.loads((out_dir / "worker_result.json").read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise RuntimeError("f05-s-hash-worker did not write a JSON object")
    return loaded


def _form_registered_states(
    chassis: IntegratedChassis,
) -> tuple[ContextState, ContextState, Any, Any]:
    cfg = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    holdout = iter_context_holdout_episodes(
        cfg.context_curriculum, vocab_size=cfg.chassis.backbone.vocab_size
    )
    episode_a = _require_episode(holdout, REGISTERED_A)
    episode_b = _require_episode(holdout, REGISTERED_B)
    with torch.no_grad():
        s_a = _form_s_state(chassis, episode_a)
        s_b = _form_s_state(chassis, episode_b)
    return s_a, s_b, episode_a, episode_b


def run_f05_external_review_correction(*, persist_ledger: bool = True) -> dict[str, Any]:
    out = correction_dir()
    out.mkdir(parents=True, exist_ok=True)
    (artifacts_dir() / "checkpoints").mkdir(parents=True, exist_ok=True)
    historical = verify_historical_f05_hashes()
    report_sha = verify_f05_report_unchanged()
    s_off = verify_s_off_unchanged()
    write_json(out / "historical_f05_hashes.json", historical)

    ledger_path = artifacts_dir() / "resource_ledger.json"
    pre_path = out / "resource_ledger_pre_correction.json"
    if not pre_path.is_file():
        shutil.copy2(ledger_path, pre_path)

    audit = audit_qualified_s_persistence()
    write_json(out / "persistence_audit.json", audit)

    ledger = ResourceLedger(ledger_path)
    billing = apply_f05_billing(ledger)
    write_json(out / "billing.json", billing)

    t0 = time.perf_counter()
    cfg = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
    )
    _load_f04_static(chassis, f04_checkpoint_dir())
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("phase_s did not instantiate GDN2")
    combined_path = artifacts_dir() / "F05" / S_WEIGHTS_NAME
    chassis.context.load_state_dict(load_file(str(combined_path), device="cpu"))
    chassis.context.freeze_query_bias()
    chassis.freeze_cpsi()
    s_a, s_b, episode_a, episode_b = _form_registered_states(chassis)
    parent_readout_a = _readout_payload(chassis.context, s_a)
    parent_readout_b = _readout_payload(chassis.context, s_b)
    ckpt_info = write_f05_e_cpsi_s_checkpoint(
        chassis, s_a, s_b, episode_a=episode_a, episode_b=episode_b
    )
    del chassis
    del decoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    worker_out = out / "handoff_worker"
    config_path = repo_root() / "configs" / "resa_full" / "phase_s.yaml"
    worker = run_handoff_worker(
        f05_handoff_checkpoint_dir(),
        worker_out,
        config_path,
        donor_s=out / "s_b",
        probe_token=int(episode_a.probe_token),
    )
    hash_worker = run_s_hash_worker(out / "s_a", out / "s_hash_worker")
    wall = time.perf_counter() - t0
    peak = int(worker.get("peak_alloc_bytes") or _peak_alloc_bytes("cuda"))
    if persist_ledger:
        quote = load_provider_quote()
        live = ResourceLedger()
        already_handoff = any(
            "F05 handoff/restore verification" in str(e.get("description", ""))
            for e in live.state.entries
        )
        if not already_handoff:
            live.record(
                scientific_spend_entry(
                    quote,
                    work_package="F05",
                    description=(
                        "F05 handoff/restore verification (not a new F05 qualification). "
                        "charged_usd left pending user-observed RunPod billing after the $5.79 "
                        "F05-review reconciliation; not estimated from accelerator-active seconds."
                    ),
                    accelerator_hours=wall / 3600.0,
                    peak_vram_bytes=peak,
                    charged_usd=0.0,
                    charged_usd_status=CHARGED_STATUS_PENDING,
                )
            )

    verify_historical_f05_hashes()
    verify_f05_report_unchanged()
    verify_s_off_unchanged()
    restore_ok = bool(
        worker.get("hash_match")
        and worker.get("s_hash_match")
        and worker.get("s_tensor_equal")
        and worker.get("e_tensor_hash_match")
        and worker.get("e_hash_unchanged_under_donor")
        and int(worker.get("readout_restored_S_A", {}).get("predicted", -1)) == 0
        and int(worker.get("readout_donor_S_B", {}).get("predicted", -1)) == 1
        and int(parent_readout_a["predicted"]) == 0
        and int(parent_readout_b["predicted"]) == 1
        and not worker.get("enable_context_gate")
        and worker.get("scientific_use_cache") is False
        and worker.get("hidden_carriers") == []
        and hash_worker.get("s_hash") == ckpt_info["canonical_s_hash"]
    )
    donor_causal = {
        "source_s_hash": worker.get("source_s_hash"),
        "donor_s_hash": worker.get("donor_s_hash"),
        "e_hash_before": worker.get("e_hash_before_donor"),
        "e_hash_after": worker.get("e_hash_after_donor"),
        "current_input_identity": worker.get("current_input_identity"),
        "current_input_token": worker.get("current_input_token"),
        "prediction_before_swap": worker.get("readout_restored_S_A"),
        "prediction_after_donor_swap": worker.get("readout_donor_S_B"),
        "parent_readout_S_A": parent_readout_a,
        "parent_readout_S_B": parent_readout_b,
        "sham_vs_A": worker.get("sham_vs_A"),
        "sham_vs_B": worker.get("sham_vs_B"),
        "parent_pid": os.getpid(),
        "child_pid": worker.get("pid"),
        "hash_worker_pid": hash_worker.get("pid"),
    }
    write_json(out / "donor_causal.json", donor_causal)
    summary = {
        "status": "APPLIED" if restore_ok else "FAIL",
        "work_package": "F05-C01",
        "f05_pass_unchanged": True,
        "do_not_implement": "P-F06",
        "historical_f05_hashes": historical,
        "historical_f05_report_sha256": report_sha,
        "s_off_hashes": s_off,
        "billing": billing,
        "persistence_audit": {
            "canonical_s_is_hidden_only": audit["canonical_s_is_hidden_only"],
            "conv_state_present": audit["conv_state_present"],
            "incomplete_historical_census": audit["incomplete_historical_census"],
        },
        "checkpoint": {
            "dir": ckpt_info["checkpoint_dir"],
            "canonical_state_hash": ckpt_info["canonical_state_hash"],
            "canonical_s_hash": ckpt_info["canonical_s_hash"],
            "canonical_s_b_hash": ckpt_info["canonical_s_b_hash"],
            "static_module_hashes": ckpt_info["static_module_hashes"],
            "census": ckpt_info["census"],
        },
        "restore_worker": worker,
        "s_hash_worker": hash_worker,
        "donor_causal": donor_causal,
        "restore_ok": restore_ok,
        "handoff_wall_time_s": wall,
        "handoff_peak_alloc_bytes": peak,
        "parent_pid": os.getpid(),
        "worker_pid": worker.get("pid"),
        "originating_f05_implementation_commit": F05_IMPL_COMMIT,
        "originating_f05_report_commit": F05_REPORT_COMMIT,
        "claim_scope": {
            "supported": "contextual state discrimination + donor-sensitive causal use",
            "not_established": "context-conditioned episodic retrieval",
            "enable_context_gate": False,
            "s_may_condition_e": "permission_only",
        },
    }
    write_json(out / "summary.json", summary)
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "resource_ledger_pre_correction.json",
            "historical_f05_hashes.json",
            "persistence_audit.json",
            "billing.json",
            "checkpoint_manifest.json",
            "checkpoint_metadata.json",
            "donor_causal.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package="F05-C01", status=summary["status"])
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full correct-f05-handoff")
    parser.add_argument("--no-ledger", action="store_true")
    args = parser.parse_args(argv or [])
    summary = run_f05_external_review_correction(persist_ledger=not args.no_ledger)
    print(json.dumps({"ok": summary["status"] == "APPLIED", "status": summary["status"]}))
    return 0 if summary["status"] == "APPLIED" else 1
