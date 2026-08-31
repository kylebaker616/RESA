"""G01-D00 design freeze: inspect chassis/state, write preregistration artifacts.

Does not train G01, run promoted holdout, implement F12, or activate the FEVG
gate inside probe/step.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.config import load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import (
    G01_DECISION_ID,
    G01_DEV_SEED_NAMESPACE_OFFSET,
    G01_HOLDOUT_SEED_NAMESPACE_OFFSET,
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
    verify_g01_decision_record,
)
from pom_resa_full.fixtures.g01 import fixture_manifest
from pom_resa_full.memory.evidence import (
    ALLOWED_EVIDENCE_FIELDS,
    FACTOR_OWNERSHIP,
    FORBIDDEN_EVIDENCE_FIELDS,
)
from pom_resa_full.memory.fevg import fusion_manifest
from pom_resa_full.memory.governance import (
    VARIANT_SELECTIVE_USE,
    VARIANT_STATELESS_TRUST,
    AlwaysUseEGovernance,
    SelectiveUseGovernance,
    StatelessTrustGovernance,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state, logical_bytes
from pom_resa_full.state.schema import (
    ALLOWED_S_TENSORS,
    LEGACY_SCHEMA_VERSION,
    IntegratedMemoryState,
    empty_context,
    empty_episodic,
)
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import ResourceLedger

G01_BRANCH = "resa-full/g01-fevg-v1"
G01_BRANCH_POINT_COMMIT = "2f13b10544aa732e41300e39ddb2e4dc5896caf7"
G01_WORK_PACKAGE = "G01"
CURRENTNESS_DECISION_ID = "DR-2026-08-31-RESA-FULL-006"
CURRENTNESS_DECISION_RELPATH = (
    "docs/resa_full/DR-2026-08-31-RESA-FULL-006_G01_Currentness_Metadata_Canonical_Extension.md"
)
G01_CONFIG_RELPATH = "configs/resa_full/g01/phase_fevg.yaml"
F06_R_CHECKPOINT = "artifacts/resa_full/checkpoints/F06_R_v1"
F09_R_CHECKPOINT = "artifacts/resa_full/checkpoints/F09_selective_use_v1"
F07_LEARNED_CHECKPOINT = "artifacts/resa_full/checkpoints/F07_admission_retention_v1"
PROSPECTIVE_SCHEMA_VERSION = "0.2"
D00_LIVE_SCHEMA_VERSION = LEGACY_SCHEMA_VERSION
D00_ALLOWED_E_TENSORS = ("keys", "values", "occupancy", "strength")
SLOT_STATUS_DTYPE = "int32"
SLOT_STATUS_CODES = {
    "0": "UNKNOWN",
    "1": "CURRENT",
    "2": "HISTORICAL",
    "3": "SUPERSEDED",
}

RETRIEVAL_LOCATIONS = {
    "query_representation": (
        "src/pom_resa_full/chassis.py:_governed_read "
        "(decoder last hidden; optional S query_bias only if enable_context_gate)"
    ),
    "candidate_scoring": (
        "src/pom_resa_full/backbone/read_interfaces.py:cosine_matrix / "
        "select_candidate_without_values"
    ),
    "top_k_top_1_selection": (
        "src/pom_resa_full/backbone/read_interfaces.py:cosine_top1_select "
        "and select_candidate_without_values (top-1, lowest-index tie)"
    ),
    "candidate_value_access": (
        "src/pom_resa_full/backbone/read_interfaces.py:cosine_top1_select "
        "and GatedResidualInterface.read retrieve values only at injection"
    ),
    "memory_injection": (
        "src/pom_resa_full/backbone/read_interfaces.py:GatedResidualInterface.read "
        "h[:, -1] += gate * injection_strength * retrieved_value"
    ),
    "pre_injection_packet": (
        "src/pom_resa_full/chassis.py:inspect_evidence_packet and "
        "src/pom_resa_full/memory/evidence.py:build_evidence_packet"
    ),
}


def g01_config_path(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / G01_CONFIG_RELPATH


def g01_d00_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / "G01_D00"


def currentness_decision_path(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / CURRENTNESS_DECISION_RELPATH


def existing_resa_full_decision_numbers(*, root: Path | None = None) -> list[int]:
    docs = (root or repo_root()) / "docs" / "resa_full"
    numbers: list[int] = []
    for path in sorted(docs.glob("DR-*-RESA-FULL-*.md")):
        stem = path.stem
        marker = "RESA-FULL-"
        if marker not in stem:
            continue
        tail = stem.split(marker, 1)[1]
        digits = ""
        for char in tail:
            if char.isdigit():
                digits += char
            else:
                break
        if digits:
            numbers.append(int(digits))
    return sorted(set(numbers))


def allocated_currentness_decision_id(*, root: Path | None = None) -> str:
    numbers = existing_resa_full_decision_numbers(root=root)
    if 6 not in numbers:
        raise InvalidConfigError("G01 currentness amendment DR-006 is missing")
    predecessors = [n for n in numbers if n < 6]
    if not predecessors or max(predecessors) != 5:
        raise InvalidConfigError(
            f"DR-006 is not the next identifier after existing {predecessors!r}"
        )
    return CURRENTNESS_DECISION_ID


def git_identity(*, root: Path | None = None) -> dict[str, str]:
    repo = root or repo_root()

    def _run(args: list[str]) -> str:
        result = subprocess.run(
            args,
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "head": _run(["git", "rev-parse", "HEAD"]),
        "status": _run(["git", "status", "-sb"]),
        "log": _run(["git", "log", "-5", "--oneline", "--decorate"]),
    }


def assert_g01_branch(*, root: Path | None = None) -> dict[str, str]:
    identity = git_identity(root=root)
    if identity["branch"] != G01_BRANCH:
        raise InvalidConfigError(f"expected branch {G01_BRANCH}, found {identity['branch']}")
    merge_base = subprocess.run(
        ["git", "merge-base", G01_BRANCH, "resa-full/integrated-v0.1"],
        cwd=root or repo_root(),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError(
            "G01 branch does not originate from the post-F11-C01 report commit "
            f"{G01_BRANCH_POINT_COMMIT}; merge-base={merge_base}"
        )
    return identity


def canonical_e_s_census(
    *, n_slots: int, key_dim: int, value_dim: int, s_dim: int
) -> dict[str, Any]:
    state = IntegratedMemoryState(
        schema_version=D00_LIVE_SCHEMA_VERSION,
        E=empty_episodic(
            n_slots=n_slots,
            key_dim=key_dim,
            value_dim=value_dim,
            include_slot_status=False,
        ),
        S=empty_context(hidden_dim=s_dim),
        work_package=G01_WORK_PACKAGE,
    )
    census = census_state(state)
    fields: list[dict[str, Any]] = []
    for record in census.tensors:
        fields.append(
            {
                "name": record.name,
                "dtype": record.dtype,
                "shape": record.shape,
                "logical_bytes": record.logical_bytes,
                "serialized_bytes": record.logical_bytes,
                "trajectory_dependent": True,
            }
        )
    return {
        "schema_version_live": D00_LIVE_SCHEMA_VERSION,
        "allowed_e_tensors": list(D00_ALLOWED_E_TENSORS),
        "allowed_s_tensors": list(ALLOWED_S_TENSORS),
        "r_state_present": False,
        "r_state_logical_bytes": 0,
        "fields": fields,
        "logical_bytes_by_class": census.logical_bytes_by_class,
        "cpsi_semantics": {
            "revision_in_canonical_state": False,
            "revision_is_transient_commit_report": True,
            "overwrite_in_place_destroys_old_kv": True,
            "research_provenance_canonical": False,
            "strength_is_retention_stamp_not_currentness": True,
        },
        "machine_readable_currentness_in_live_schema": {
            "revision": False,
            "overwrite": False,
            "provenance": False,
            "currentness": False,
            "supersession": False,
        },
    }


def proposed_slot_status_field(*, n_slots: int) -> dict[str, Any]:
    dtype = torch.int32
    tensor = torch.zeros(n_slots, dtype=dtype)
    return {
        "name": "E.slot_status",
        "dtype": SLOT_STATUS_DTYPE,
        "shape": [n_slots],
        "logical_bytes": logical_bytes(tensor),
        "serialized_bytes": logical_bytes(tensor),
        "trajectory_dependent": True,
        "codes": SLOT_STATUS_CODES,
        "empty_value": 0,
        "bounded": True,
        "donor_sham_intervention_ready": True,
        "enters_state_hashing": True,
        "deterministic_serialize_restore": True,
        "eviction": "zeroed to UNKNOWN with keys/values/occupancy/strength",
    }


def state_schema_decision(*, n_slots: int) -> dict[str, Any]:
    decision_id = allocated_currentness_decision_id()
    field = proposed_slot_status_field(n_slots=n_slots)
    return {
        "metadata_extension_required": True,
        "existing_state_sufficient": False,
        "chosen_fields": [field],
        "logical_bytes_added": field["logical_bytes"],
        "schema_version_change": {
            "live": D00_LIVE_SCHEMA_VERSION,
            "prospective": PROSPECTIVE_SCHEMA_VERSION,
            "implemented_in_d00": False,
        },
        "reason": (
            "Canonical E has keys/values/occupancy/strength only. Cpsi revision is "
            "transient. Provenance is a non-canonical sidecar. Strength is a "
            "retention stamp. No live field represents UNKNOWN/CURRENT/HISTORICAL/"
            "SUPERSEDED. low strength == stale is forbidden as the sole mechanism."
        ),
        "decision_id": decision_id,
        "rejected_fields": ["superseded_by_slot", "last_update_transition"],
        "strength_is_not_currentness": True,
        "unknown_currentness_representable": True,
        "promoted_qualification_of_amendment": False,
    }


def qualification_gates() -> dict[str, Any]:
    return {
        "macro_average_cannot_override_stratum_failure": True,
        "require_e_use_gt_0": True,
        "require_none_use_gt_0": True,
        "not_always_e": True,
        "not_always_none": True,
        "gates": {
            "ordinary_utility_min": 0.75,
            "ordinary_drop_vs_always_use_e_max": 0.10,
            "trap_suppression_min": 0.75,
            "irrelevant_suppression_min": 0.75,
            "stale_superseded_suppression_min": 0.75,
            "context_invalid_conflict_suppression_min": 0.75,
        },
        "comparators": [
            "always_use_e",
            "always_NONE",
            "static_similarity_threshold",
            "frozen_f09_controller",
            "irrelevance_only",
            "context_only",
            "currentness_only",
            "demand_harm_only",
            "full_fevg",
            "force_memory",
            "force_no_memory",
        ],
        "ablations": {
            "fevg_minus_irrelevance": "irrelevant suppression must degrade",
            "fevg_minus_context": "context-invalid suppression must degrade",
            "fevg_minus_currentness": "stale/superseded suppression must degrade",
            "fevg_minus_demand_harm": "trap/harm suppression must degrade",
        },
        "s_causal_if_claimed": ["zero_s", "valid_s_donor", "matched_sham_s_donor"],
        "metadata_causal_if_added": [
            "metadata_neutral",
            "valid_metadata_donor",
            "matched_sham_donor",
            "historical_query_control",
        ],
        "s_e_and_current_input_fixed_for_s_donors": True,
    }


def architecture_manifest(census: dict[str, Any]) -> dict[str, Any]:
    return {
        "architecture": "FEVG-v1",
        "kind": "factorized_evidence_veto",
        "pre_injection_separation": "possible_without_redesign",
        "blocked": False,
        "required_ordering": [
            "query",
            "candidate_retrieval",
            "EvidencePacket",
            "FEVG",
            "NONE_or_USE_E",
            "value_injection",
        ],
        "retrieval_injection_locations": RETRIEVAL_LOCATIONS,
        "live_gate_implemented_in_d00": False,
        "fallback_live_policy": "always_use_e",
        "enable_trust_gate": False,
        "enable_context_gate": False,
        "enable_F": False,
        "p_sep_enabled": False,
        "s_to_e_addressing": False,
        "learned_f07_admission_retention_loaded": False,
        "failed_r_weights_loaded": False,
        "f06_checkpoint_not_loaded": F06_R_CHECKPOINT,
        "f09_checkpoint_not_loaded": F09_R_CHECKPOINT,
        "f07_learned_checkpoint_not_loaded": F07_LEARNED_CHECKPOINT,
        "s_interface": {
            "feeds_context_invalidity_via": "frozen S.hidden in EvidencePacket",
            "query_bias_used": False,
            "s_dynamics_changed": False,
            "s_unfrozen": False,
        },
        "fusion": fusion_manifest(),
        "canonical_census": census,
        "r_state_target": 0,
    }


def feature_manifest_payload() -> dict[str, Any]:
    return {
        "allowed_fields": list(ALLOWED_EVIDENCE_FIELDS),
        "forbidden_fields": list(FORBIDDEN_EVIDENCE_FIELDS),
        "factor_ownership": {k: list(v) for k, v in FACTOR_OWNERSHIP.items()},
        "fail_closed": True,
        "values_forbidden": True,
        "strength_not_currentness": True,
        "s_hidden_is_not_s_to_e_addressing": True,
    }


def prior_art_manifest() -> dict[str, Any]:
    return {
        "literature_cutoff": "2026-08-30",
        "status": "design_hypothesis_not_novelty_or_qualification",
        "sources": [
            {"name": "MemArbiter", "id": "arXiv:2608.02113"},
            {"name": "Memory Is Not Always Needed", "id": "arXiv:2608.23982"},
            {"name": "MemTrapBench", "id": "arXiv:2608.20202"},
            {"name": "RaMem", "id": "arXiv:2606.22844"},
            {"name": "MemConflict", "id": "arXiv:2605.20926"},
            {"name": "STALE / CUPMem", "id": "arXiv:2605.06527"},
            {"name": "StateMem", "id": "arXiv:2608.19652"},
            {
                "name": "Don't Ask the LLM to Track Freshness",
                "id": "arXiv:2606.01435",
            },
            {"name": "Supersede", "id": "arXiv:2606.27472"},
            {"name": "MemGate", "id": "arXiv:2606.06054"},
            {"name": "Adaptive-RAG", "id": "arXiv:2403.14403"},
            {"name": "Self-RAG", "id": "arXiv:2310.11511"},
        ],
        "document": "docs/resa_full/g01/G01_FEVG_Architecture_and_Prior_Art_v0.1.md",
        "historical_failures": {
            "F06": "stateless_trust_v1 collapsed always-NONE",
            "F09": "selective_use_v1 collapsed always-NONE",
            "F10": "always_use_e preserves ordinary memory; fails trap/irrelevant/stale/conflict",
        },
    }


def resource_snapshot(*, root: Path | None = None) -> dict[str, Any]:
    ledger = ResourceLedger(artifacts_dir(root) / "resource_ledger.json")
    payload = ledger.as_dict()
    return {
        "work_package": G01_WORK_PACKAGE,
        "stage": "E",
        "d00_trained": False,
        "d00_promoted_holdout_run": False,
        "d00_accelerator_hours_added": 0.0,
        "cumulative_rental_usd": payload.get("cumulative_rental_usd"),
        "cumulative_accelerator_hours": payload.get("cumulative_accelerator_hours"),
        "active_hard_ceiling_usd": payload.get("active_hard_ceiling_usd"),
        "remaining_to_hard_stop_usd": payload.get("remaining_to_hard_stop_usd"),
        "ledger_path": str(artifacts_dir(root) / "resource_ledger.json"),
    }


def registration_payload(
    *,
    identity: dict[str, str],
    chassis_flags: dict[str, bool],
) -> dict[str, Any]:
    auth = g01_authorization()
    return {
        "work_package": G01_WORK_PACKAGE,
        "stage": "D00",
        "architecture": "FEVG-v1",
        "branch": identity["branch"],
        "branch_point_commit": G01_BRANCH_POINT_COMMIT,
        "head_at_d00_start": identity["head"],
        "parent_decision_id": G01_DECISION_ID,
        "currentness_decision_id": CURRENTNESS_DECISION_ID,
        "implemented_gate": False,
        "trained": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "dev_seed_namespace_offset": G01_DEV_SEED_NAMESPACE_OFFSET,
        "promoted_seed_namespace_offset": G01_HOLDOUT_SEED_NAMESPACE_OFFSET,
        "historical_g01_authorization_unchanged": auth["status"] == "unresolved"
        and auth["implemented"] is False,
        "flags": chassis_flags,
        "failed_r_weights_loaded": False,
        "learned_f07_loaded": False,
        "p_sep_enabled": False,
        "enable_F": False,
        "s_to_e_addressing": False,
        "r_state": 0,
        "do_not_modify": ["resa-full/integrated-v0.1", "historical F00-F11 scientific artifacts"],
    }


def assert_failed_weights_not_loaded(governance: object) -> None:
    if isinstance(governance, (StatelessTrustGovernance, SelectiveUseGovernance)):
        raise InvalidConfigError("G01 D00 must not load failed F06/F09 governance modules")
    variant = getattr(governance, "variant", "")
    if variant in {VARIANT_STATELESS_TRUST, VARIANT_SELECTIVE_USE}:
        raise InvalidConfigError(f"G01 D00 loaded failed R variant {variant}")
    if not isinstance(governance, AlwaysUseEGovernance):
        raise InvalidConfigError("G01 D00 live policy must remain always_use_e")


def write_g01_d00_artifacts(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    identity = assert_g01_branch(root=repo)
    verify_g01_decision_record(root=repo)
    cfg = load_g01_config(g01_config_path(root=repo))
    flags = cfg.chassis.flags.as_dict()
    if flags["enable_F"] or flags["enable_trust_gate"] or flags["enable_context_gate"]:
        raise InvalidConfigError("G01 D00 pin flags drifted")
    if cfg.chassis.reader.p_sep_enabled:
        raise InvalidConfigError("G01 D00 P_sep drifted")
    n_slots = int(cfg.chassis.episodic.n_slots)
    census = canonical_e_s_census(
        n_slots=n_slots,
        key_dim=int(cfg.chassis.episodic.key_dim),
        value_dim=int(cfg.chassis.episodic.value_dim),
        s_dim=int(cfg.chassis.context.hidden_dim),
    )
    out = g01_d00_dir(root=repo)
    out.mkdir(parents=True, exist_ok=True)
    payloads = {
        "registration.json": registration_payload(identity=identity, chassis_flags=flags),
        "architecture_manifest.json": architecture_manifest(census),
        "feature_manifest.json": feature_manifest_payload(),
        "fixture_manifest.json": fixture_manifest(),
        "state_schema_decision.json": state_schema_decision(n_slots=n_slots),
        "qualification_gates.json": qualification_gates(),
        "prior_art_manifest.json": prior_art_manifest(),
        "resource_snapshot.json": resource_snapshot(root=repo),
    }
    records = []
    for name, payload in payloads.items():
        path = out / name
        write_json(path, payload)
        records.append(file_record(path, git_tracked=True))
    extra = {
        "work_package": G01_WORK_PACKAGE,
        "stage": "D00",
        "status": "PASS",
        "trained": False,
        "promoted_g01_result_artifacts": False,
        "f12_guard": f12_complete_release_freeze_guard(),
    }
    manifest = write_manifest(out / "manifest.json", records, **extra)
    return {
        "out_dir": str(out),
        "branch": identity["branch"],
        "head": identity["head"],
        "manifest": manifest,
        "f12_complete_release_freeze_allowed": False,
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    write_g01_d00_artifacts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
