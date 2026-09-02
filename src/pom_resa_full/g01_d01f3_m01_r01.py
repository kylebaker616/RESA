"""G01-D01F3-M01-R01: requalify the minimal Qwen3-8B G01 substrate.

Prospective correction of slot-intervention semantics after M01-D01. Does not
rewrite sealed M01, train FEVG/governance, change the reader/PCA/ALT-B/
EncodeValue scale, restore or train the learned router, retune Cpsi, enable
S->E gating, activate F or P_sep, open 61000, use 62000-63999, evaluate 63000,
implement F12, or merge into the canonical 0.6B branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_HIDDEN,
    QWEN3_8B_REVISION,
    build_qwen3_8b,
    pin_payload,
    tokenizer_and_generation_semantics,
)
from pom_resa_full.backbone.read_interfaces import select_candidate_without_values
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
    tensor_sha256,
)
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import isolate_occupied_slot, permute_values
from pom_resa_full.eval.oracle_reader import SELECTIVE_PASS
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import LOADS, VARIANTS
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    eligible_token_ids,
    load_r01_holdout_bindings,
)
from pom_resa_full.fixtures.g01_d01f3_m01_r01_holdout import (
    DEV_CANARY_OFFSET,
    DONOR_CONSTRUCTION,
    GOVERNING_SEED_OFFSET,
    INTERVENTION_PLAIN_LOADS,
    MIN_BASELINE_CORRECT,
    N_PERMUTATIONS,
    N_POOL,
    N_S_POOL,
    PERMUTATION_CANARY_LOAD,
    PERMUTATION_MASTER_SEED,
    R01_DEV_NAMESPACE,
    R01_HOLDOUT_NAMESPACE,
    S_CONTEXT_OFFSET,
    VARIANT_SEED_OFFSET,
    assign_r01_s_context,
    blocked_tokens,
    canary_bindings,
    freeze_generator_registration,
    freeze_intervention_selection,
    iter_cpsi_holdout_episodes,
    iter_e_holdout_episodes,
    iter_r01_s_holdout,
    r01_seed,
    reconstruct_s01_squalification_assignment,
    s01_squalification_episodes,
    sample_pool,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    S01_REPORT_COMMIT,
    USER_OBSERVED_CUMULATIVE_USD,
    assert_allowed_8b_lineage_branch,
    g01_d01f2_dir,
)
from pom_resa_full.g01_d01f2 import (
    CLASS_C as D01F2_CLASS_C,
)
from pom_resa_full.g01_d01f2 import (
    DIR_NAME as D01F2_DIR_NAME,
)
from pom_resa_full.g01_d01f2 import (
    REQUIRED_ARTIFACTS as D01F2_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_c01 import (
    BASIC_E_MIN,
    EXPECTED_E01_ROUTER_SHA256,
    run_cpsi_episode,
    run_false_overwrite_checks,
    write_cpsi_event,
)
from pom_resa_full.g01_d01f2_c01 import (
    CLASS_A as C01_CLASS_A,
)
from pom_resa_full.g01_d01f2_c01 import (
    DIR_NAME as C01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_c01 import (
    REQUIRED_ARTIFACTS as C01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_d01 import (
    DIR_NAME as D01F2_D01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_d01 import (
    REQUIRED_ARTIFACTS as D01F2_D01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_e01 import (
    CLASS_A as E01_CLASS_A,
)
from pom_resa_full.g01_d01f2_e01 import (
    DIR_NAME as E01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    F03_CONTROL_MAX_ACCURACY,
    F03_WRITER_MIN_ACCURACY,
    SEALED_VALUE_SCALE,
    VARIANT_MIN_ACCURACY,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _spawn,
    _write_csv,
    inherited_compact_bytes,
    native_4096_present,
    oracle_canary,
    probe_episode,
    r01_holdout_path,
    run_episode_writes,
)
from pom_resa_full.g01_d01f2_e01 import (
    REQUIRED_ARTIFACTS as E01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_r01 import (
    ALT_B_NPY,
    PCA_NPY,
    snapshot_d01f2_d01_artifacts,
    snapshot_dir_artifacts,
    verify_sealed,
)
from pom_resa_full.g01_d01f2_r01 import (
    CLASS_A as READER_CLASS_A,
)
from pom_resa_full.g01_d01f2_r01 import (
    DIR_NAME as READER_DIR_NAME,
)
from pom_resa_full.g01_d01f2_r01 import (
    REQUIRED_ARTIFACTS as READER_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_s01 import (
    CLASS_A as S01_CLASS_A,
)
from pom_resa_full.g01_d01f2_s01 import (
    DIR_NAME as S01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_s01 import (
    EXPECTED_C01_CPSI_SHA256,
    compact_es_bytes,
    confusion_and_per_context,
    donor_rows,
    e_hash,
    form_s_state,
    readout_rows,
    s_hash,
)
from pom_resa_full.g01_d01f2_s01 import (
    REQUIRED_ARTIFACTS as S01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f3_m01 import (
    CLASS_B as M01_CLASS_B,
)
from pom_resa_full.g01_d01f3_m01 import (
    DIR_NAME as M01_DIR_NAME,
)
from pom_resa_full.g01_d01f3_m01 import (
    MATCH_MIN_COSINE,
    assert_m01_provenance,
    build_m01_chassis,
    config_path,
    e01_dir,
    environment_lock,
    load_frozen_s,
    r01_dir,
    s01_dir,
    s01_static_path,
)
from pom_resa_full.g01_d01f3_m01 import (
    REQUIRED_ARTIFACTS as M01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f3_m01 import (
    WORK_PACKAGE as M01_WORK_PACKAGE,
)
from pom_resa_full.g01_d01f3_m01 import (
    assert_firewalls as assert_m01_firewalls,
)
from pom_resa_full.g01_d01f3_m01_d01 import (
    CLASS_D as D01_PRIMARY,
)
from pom_resa_full.g01_d01f3_m01_d01 import (
    DIR_NAME as D01_DIR_NAME,
)
from pom_resa_full.g01_d01f3_m01_d01 import (
    M01_EVIDENCE_COMMIT,
    M01_REPORT_COMMIT,
    discover_m01_report_commit,
    frozen_slot_permutations,
    permute_episodic,
)
from pom_resa_full.g01_d01f3_m01_d01 import (
    REQUIRED_ARTIFACTS as D01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.interventions.restore import (
    SNAPSHOT_INPUT,
    compare_logits,
    write_restore_snapshot,
)
from pom_resa_full.interventions.runtime import RuntimeOverrides
from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_SCHEMA_VERSION,
    IntegratedMemoryState,
    empty_adopted_8b_state,
    replace_component,
    validate_g01_8b_schema,
)
from pom_resa_full.state.serializer import load_state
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
from pom_resa_full.training.curriculum import BindingEvent, PersistenceEpisode, cue_ids

WORK_PACKAGE = "G01-D01F3-M01-R01"
DIR_NAME = "G01_D01F3_M01_R01_8B_Substrate_Requalification"
D01_EVIDENCE_COMMIT = "2585f584520ccb7857e8fbfc6c9383bef082df39"
D01_REPORT_SUBJECT = "docs(G01-D01F3-M01-D01): record 8B router/slot-intervention autopsy"
D01_REPORT_COMMIT = "ecf2c5d147927d48851135be8bd55ead68ec8c06"
DECISION_RECORD_ID = "DR-2026-09-01-RESA-FULL-012"
E_PLAIN_MIN = F03_WRITER_MIN_ACCURACY
E_VARIANT_MIN = VARIANT_MIN_ACCURACY
CPSI_MIN = 0.75
EXPECTED_COMPACT_BYTES = 131584
PRIOR_FAILED_RUN_WALL_S = 811.418 + 913.440
PRIOR_FAILED_RUN_HOURS = PRIOR_FAILED_RUN_WALL_S / 3600.0
PRIOR_FAILED_RUN_REASON = "schema_0_3_e_hash_dropped_S; m01_restore_worker_stamped_m01_work_package"

CLASS_A = "8B_G01_SUBSTRATE_ADOPTION_PASS_CORRECTED"
CLASS_B = "8B_MINIMAL_SUBSTRATE_BASELINE_REGRESSION"
CLASS_C = "8B_MINIMAL_SUBSTRATE_LOCALITY_FAILURE"
CLASS_D = "8B_DETERMINISTIC_CPSI_REGRESSION"
CLASS_E = "8B_INTEGRATED_READER_OR_S_REGRESSION"
CLASS_F = "8B_SUBSTRATE_COMPACT_RESTORE_FAILURE"
CLASS_G = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "integration_holdout_manifest.json",
    "e_baseline.csv",
    "full_capacity_failure_analysis.csv",
    "corrected_intervention_registration.json",
    "targeted_slot_interventions.csv",
    "permutation_canary.csv",
    "deterministic_cpsi_regression.csv",
    "reader_regression.json",
    "s_regression.json",
    "integrated_capability_regression.json",
    "compact_schema_manifest.json",
    "state_census.json",
    "restore_replay.json",
    "hidden_carrier_audit.json",
    "always_use_failure_canary.csv",
    "serving_semantics_status.json",
    "substrate_freeze_manifest.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def c01_dir() -> Path:
    return artifacts_dir() / C01_DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_d01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{D01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == D01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != D01_EVIDENCE_COMMIT:
                raise InvalidConfigError("M01-D01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("M01-D01 report commit not found above the evidence parent")


def assert_r01_provenance() -> dict[str, str]:
    pin = assert_m01_provenance()
    if pin["branch"] != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {pin['branch']}")
    m01_report = discover_m01_report_commit()
    if m01_report != M01_REPORT_COMMIT:
        raise InvalidConfigError(f"discovered M01 REPORT {m01_report} != {M01_REPORT_COMMIT}")
    d01_report = discover_d01_report_commit()
    if d01_report != D01_REPORT_COMMIT:
        raise InvalidConfigError(f"discovered M01-D01 REPORT {d01_report} != {D01_REPORT_COMMIT}")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    feasibility_head = _git("rev-parse", FEASIBILITY_BRANCH)
    if feasibility_head != S01_REPORT_COMMIT:
        raise InvalidConfigError(
            "feasibility branch must remain frozen at "
            f"{S01_REPORT_COMMIT}, found {feasibility_head}"
        )
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    _ = assert_allowed_8b_lineage_branch()
    return {
        **pin,
        "m01_evidence_commit": M01_EVIDENCE_COMMIT,
        "m01_report_commit": m01_report,
        "d01_evidence_commit": D01_EVIDENCE_COMMIT,
        "d01_report_commit": d01_report,
        "historical_0_6b_head": g01_head,
        "feasibility_head": feasibility_head,
    }


def assert_firewalls() -> None:
    assert_m01_firewalls()
    if G01_PROMOTED_OFFSET != 61000:
        raise InvalidConfigError("promoted offset drifted")
    if MT3_PROMOTED_NAMESPACE_START != 63000:
        raise InvalidConfigError("MT3 promoted namespace drifted")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 complete-release freeze must remain blocked")
    assert_promoted_61000_untouched()


def freeze_pass_thresholds() -> dict[str, Any]:
    return {
        "frozen_before_execution": True,
        "e_plain_ladder_min": E_PLAIN_MIN,
        "e_variant_min": E_VARIANT_MIN,
        "cpsi_revision_min": CPSI_MIN,
        "basic_e_subset_min": BASIC_E_MIN,
        "squal_readout_min_accuracy": 0.875,
        "squal_donor_min_accuracy": 0.875,
        "squal_sham_max_accuracy": 0.625,
        "match_min_cosine": MATCH_MIN_COSINE,
        "do_not_tune_cpsi_threshold": True,
        "max_touched": 1,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "schema_version": G01_8B_SCHEMA_VERSION,
        "learned_router_utility": "NOT_EARNED",
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "no_perfect_32_requirement_added_after_d01": True,
        "do_not_improve_metrics": True,
        "conditional_locality_on_baseline_correct": True,
        "unconditional_baseline_reported_separately": True,
    }


def classify_r01(
    *,
    hidden_carrier: bool,
    native_4096: bool,
    compact_ok: bool,
    schema_ok: bool,
    baseline_ok: bool | None,
    locality_ok: bool | None,
    permutation_ok: bool | None,
    cpsi_ok: bool | None,
    reader_ok: bool | None,
    s_ok: bool | None,
    restore_ok: bool | None,
) -> str:
    if hidden_carrier or native_4096 or not compact_ok or not schema_ok:
        return CLASS_G
    if baseline_ok is False:
        return CLASS_B
    if locality_ok is False or permutation_ok is False:
        return CLASS_C
    if cpsi_ok is False:
        return CLASS_D
    if reader_ok is False or s_ok is False:
        return CLASS_E
    if restore_ok is False:
        return CLASS_F
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    return {
        "primary": primary,
        "authorizes_prospective_g01_8b_governance_package": primary == CLASS_A,
        "authorizes_governance_training": False,
        "governance_training_authorized": False,
        "authorizes_61000": False,
        "authorizes_63000": False,
        "authorizes_f12": False,
        "authorizes_canonical_pom_confirmation": False,
        "authorizes_history_conditioned_acquisition": False,
        "authorizes_f": False,
        "authorizes_learned_f07": False,
        "authorizes_p_sep": False,
        "authorizes_s_to_e_context_gate": False,
        "authorizes_learned_router_restoration": False,
        "sealed_m01_not_rewritten": True,
        "next_dependency_if_pass": (
            "NEXT separate governance-readiness package must first bridge public "
            "semantic MemoryTrap to the actual compact-E interface, demonstrate a "
            "legitimate useful-vs-harmful selective-memory surface, and prospectively "
            "freeze the governance architecture/training gate"
        ),
        "does_not_convert_branch_to_canonical_confirmatory_pom": True,
    }


def preserve_snapshot_identity(
    chassis: IntegratedChassis,
    *,
    work_package: str,
    schema_version: str,
) -> None:
    """Undo M01 chassis stamps so a restored R01 snapshot keeps its identity.

    ``build_m01_chassis`` always writes ``G01-D01F3-M01`` onto ``state.work_package``.
    Canonical ``hash_state`` includes that label, so an R01 restore worker that
    reuses the sealed M01 worker would fail even when E, S, and logits match.
    """
    chassis.state.work_package = work_package
    chassis.state.schema_version = schema_version


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
    s_static_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    state = load_state(snapshot)
    snapshot_wp = state.work_package
    snapshot_schema = state.schema_version
    if snapshot_schema != G01_8B_SCHEMA_VERSION:
        raise InvalidConfigError("restore snapshot is not schema 0.3")
    validate_g01_8b_schema(state)
    if native_4096_present(state):
        raise InvalidConfigError("restored E has native 4096-d tensors")
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b, state=state)
    preserve_snapshot_identity(chassis, work_package=snapshot_wp, schema_version=snapshot_schema)
    load_frozen_s(chassis, s_static_path)
    loaded_hash = hash_state(chassis.state)
    loaded_e = e_hash(chassis.state)
    loaded_s = s_hash(chassis.state)
    input_ids = torch.load(snapshot / SNAPSHOT_INPUT, map_location="cpu", weights_only=True)
    logits = chassis.probe(input_ids)
    unrelated_path = snapshot / "unrelated_input.pt"
    unrelated_pred = None
    if unrelated_path.is_file():
        unrelated_ids = torch.load(unrelated_path, map_location="cpu", weights_only=True)
        unrelated_pred = int(chassis.probe(unrelated_ids)[0, -1].argmax().item())
    s_pred = int(chassis.context.readout.predict(chassis.state.S.hidden))  # type: ignore[union-attr]
    carriers = chassis.hidden_carrier_scan()
    result = {
        "pid": os.getpid(),
        "schema_version": chassis.state.schema_version,
        "work_package": chassis.state.work_package,
        "restored_state_hash": loaded_hash,
        "restored_e_hash": loaded_e,
        "restored_s_hash": loaded_s,
        "after_probe_state_hash": hash_state(chassis.state),
        "hidden_carriers": carriers,
        "native_4096_present": native_4096_present(chassis.state),
        "compact_bytes": compact_es_bytes(chassis.state),
        "pca_sha256": pca.w_down_sha256(),
        "alt_b_sha256": alt_b.w_down_sha256(),
        "router": "FirstEmptyRouter",
        "cpsi": "DeterministicThresholdConsolidator",
        "predicted": int(logits[0, -1].argmax().item()),
        "unrelated_predicted": unrelated_pred,
        "s_readout_predicted": s_pred,
        "received_provenance": False,
        "received_prior_tokens": False,
        "received_old_kv": False,
        "received_transcript": False,
        "received_optimizer": False,
        "received_context_label": False,
        "received_learned_router": False,
        "received_learned_cpsi": False,
        "use_cache": False,
    }
    torch.save(logits.detach().cpu(), out_dir_path / "logits.pt")
    write_json(out_dir_path / "worker_result.json", result)
    decoder.assert_still_frozen()
    return result


def _weighted_mean(rows: list[dict[str, Any]], key: str, *, n_key: str = "n") -> float:
    total_n = sum(int(r[n_key]) for r in rows)
    if total_n <= 0:
        return 0.0
    return sum(float(r[key]) * int(r[n_key]) for r in rows) / float(total_n)


def _accuracy(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(int(r["correct"]) for r in rows) / float(len(rows))


def _last_logprobs(logits: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits[0, -1].float(), dim=-1)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def schema_contract(state: IntegratedMemoryState) -> dict[str, Any]:
    validate_g01_8b_schema(state)
    if state.E is None or state.S is None:
        raise InvalidConfigError("schema 0.3 requires E and S")
    e_bytes = inherited_compact_bytes(state)
    s_bytes = int(state.S.hidden.numel() * state.S.hidden.element_size())
    total = compact_es_bytes(state)
    return {
        "schema_version": state.schema_version,
        "e_keys": f"{list(state.E.keys.shape)} {str(state.E.keys.dtype).replace('torch.', '')}",
        "e_values": (
            f"{list(state.E.values.shape)} {str(state.E.values.dtype).replace('torch.', '')}"
        ),
        "occupancy": (
            f"{list(state.E.occupancy.shape)} {str(state.E.occupancy.dtype).replace('torch.', '')}"
        ),
        "strength": (
            f"{list(state.E.strength.shape)} {str(state.E.strength.dtype).replace('torch.', '')}"
        ),
        "slot_status": (
            f"{list(state.E.slot_status.shape)} "
            f"{str(state.E.slot_status.dtype).replace('torch.', '')}"
            if state.E.slot_status is not None
            else "absent"
        ),
        "s_hidden": (
            f"{list(state.S.hidden.shape)} {str(state.S.hidden.dtype).replace('torch.', '')}"
        ),
        "f_absent": state.F is None,
        "r_state_absent": state.R_state is None,
        "e_context_signature_absent": True,
        "e_logical_bytes": e_bytes,
        "s_logical_bytes": s_bytes,
        "logical_bytes": total,
        "expected_order_bytes": EXPECTED_COMPACT_BYTES,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "recomputed_from_actual_tensors": True,
        "compact_ok": total <= HARD_CEILING_BYTES,
    }


def binding_trace(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    writes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cue_write = {int(row["cue_token"]): row for row in writes}
    rows: list[dict[str, Any]] = []
    assert chassis.state.E is not None
    for probe_index, event in enumerate(episode.probes):
        cue = cue_ids(event)
        logits = chassis.probe(cue)
        logp = _last_logprobs(logits)
        pred = int(logits[0, -1].argmax().item())
        query = chassis.writer.encode_key(chassis.decoder, cue)
        selection = select_candidate_without_values(query, chassis.state.E)
        write = cue_write.get(int(event.cue_token), {})
        provenance = int(write.get("selected_slot", -1))
        write_index = int(write.get("write_index", probe_index))
        scores = selection.scores.detach().float().cpu()
        correct_rank = -1
        if provenance >= 0 and provenance < int(scores.numel()):
            target_score = float(scores[provenance].item())
            occupied = [
                i for i, occ in enumerate(chassis.state.E.occupancy.tolist()) if float(occ) > 0.0
            ]
            correct_rank = 1 + sum(
                1 for idx in occupied if float(scores[idx].item()) > target_score
            )
        target_lp = float(logp[int(event.answer_token)].item())
        pred_lp = float(logp[pred].item())
        rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "seed": episode.seed,
                "probe_index": probe_index,
                "binding_id": f"write{write_index}",
                "write_index": write_index,
                "cue_token": int(event.cue_token),
                "registered_answer": int(event.answer_token),
                "predicted": pred,
                "correct": int(pred == int(event.answer_token)),
                "physical_slot": provenance,
                "retrieved_slot": (
                    selection.selected_slot if selection.selected_slot is not None else -1
                ),
                "correct_key_rank": correct_rank,
                "top1_cosine": float(selection.top1_score),
                "top1_top2_margin": float(selection.score_margin),
                "target_logprob": target_lp,
                "predicted_token_logprob": pred_lp,
                "target_logprob_margin": target_lp - pred_lp,
            }
        )
    return rows


def select_semantic_roles(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if int(row["correct"]) == 1]
    eligible.sort(key=lambda row: (int(row["write_index"]), int(row["probe_index"])))
    if len(eligible) < MIN_BASELINE_CORRECT:
        return {
            "evaluable": False,
            "status": "NOT_EVALUABLE_BASELINE_CAPACITY",
            "n_baseline_correct": len(eligible),
            "target": None,
            "donor": None,
            "unrelated": None,
        }
    return {
        "evaluable": True,
        "status": "EVALUABLE",
        "n_baseline_correct": len(eligible),
        "target": eligible[0],
        "donor": eligible[1],
        "unrelated": eligible[2],
    }


def semantic_value_donor_state(
    original: IntegratedMemoryState,
    *,
    target_slot: int,
    donor_slot: int,
) -> IntegratedMemoryState:
    if original.E is None:
        raise InvalidConfigError("semantic donor requires E")
    e = original.E.clone()
    e.values = e.values.clone()
    e.values[int(target_slot)] = original.E.values[int(donor_slot)].detach().clone()
    parent = hash_state(original)
    swapped = replace_component(
        original,
        E=e,
        metadata={
            **original.metadata,
            "intervention_id": (f"semantic-value-donor:{int(target_slot)}:from:{int(donor_slot)}"),
        },
    )
    return swapped.with_parent(parent, increment=True)


def assert_semantic_donor_locality(
    before: IntegratedMemoryState,
    after: IntegratedMemoryState,
    *,
    target_slot: int,
    donor_slot: int,
) -> dict[str, Any]:
    if before.E is None or after.E is None:
        raise InvalidConfigError("semantic donor locality requires E")
    key_unchanged = bool(
        torch.equal(before.E.keys[target_slot].cpu(), after.E.keys[target_slot].cpu())
    )
    value_replaced = bool(
        torch.equal(after.E.values[target_slot].cpu(), before.E.values[donor_slot].cpu())
    )
    occ_unchanged = bool(
        torch.equal(before.E.occupancy[target_slot].cpu(), after.E.occupancy[target_slot].cpu())
    )
    strength_unchanged = bool(
        torch.equal(before.E.strength[target_slot].cpu(), after.E.strength[target_slot].cpu())
    )
    status_unchanged = True
    if before.E.slot_status is not None and after.E.slot_status is not None:
        status_unchanged = bool(
            torch.equal(
                before.E.slot_status[target_slot].cpu(), after.E.slot_status[target_slot].cpu()
            )
        )
    try:
        assert_untouched_slots(before.E, after.E, touched={int(target_slot)})
        untouched_ok = True
    except Exception:
        untouched_ok = False
    return {
        "target_key_unchanged": key_unchanged,
        "target_value_replaced_by_donor": value_replaced,
        "target_occupancy_unchanged": occ_unchanged,
        "target_strength_unchanged": strength_unchanged,
        "target_slot_status_unchanged": status_unchanged,
        "unrelated_slots_byte_identical": untouched_ok,
        "state_ok": (
            key_unchanged
            and value_replaced
            and occ_unchanged
            and strength_unchanged
            and status_unchanged
            and untouched_ok
        ),
        "donor_construction": DONOR_CONSTRUCTION,
    }


def _probe_pred(chassis: IntegratedChassis, cue: int, answer: int) -> dict[str, Any]:
    event = BindingEvent(cue_token=int(cue), answer_token=int(answer))
    logits = chassis.probe(cue_ids(event))
    pred = int(logits[0, -1].argmax().item())
    return {"predicted": pred, "correct": int(pred == int(answer))}


def run_corrected_interventions(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    writes: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> tuple[bool, str, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    if chassis.state.E is None:
        return True, "NO_E", rows
    original = chassis.state.clone()
    assert original.E is not None
    _ = writes
    roles = select_semantic_roles(baseline_rows)
    meta = {
        "n_bindings": episode.n_bindings,
        "variant": episode.variant,
        "seed": episode.seed,
        "n_baseline_correct": roles["n_baseline_correct"],
        "status": roles["status"],
        "donor_construction": DONOR_CONSTRUCTION,
    }
    if not roles["evaluable"]:
        rows.append({**meta, "kind": "corrected_targeted_semantic_donor", "ok": 0, "evaluable": 0})
        chassis.state = original
        return True, str(roles["status"]), rows
    target = roles["target"]
    donor = roles["donor"]
    unrelated = roles["unrelated"]
    target_slot = int(target["physical_slot"])
    donor_slot = int(donor["physical_slot"])
    unrelated_slot = int(unrelated["physical_slot"])
    donor_state = semantic_value_donor_state(
        original, target_slot=target_slot, donor_slot=donor_slot
    )
    locality = assert_semantic_donor_locality(
        original, donor_state, target_slot=target_slot, donor_slot=donor_slot
    )
    chassis.state = donor_state
    after_target = _probe_pred(chassis, int(target["cue_token"]), int(target["registered_answer"]))
    after_unrelated = _probe_pred(
        chassis, int(unrelated["cue_token"]), int(unrelated["registered_answer"])
    )
    after_donor_dir = _probe_pred(
        chassis, int(target["cue_token"]), int(donor["registered_answer"])
    )
    target_changed = after_target["predicted"] != int(target["registered_answer"])
    donor_direction = after_donor_dir["predicted"] == int(donor["registered_answer"])
    unrelated_hold = (
        int(unrelated["correct"]) == 1
        and after_unrelated["predicted"] == int(unrelated["predicted"])
        and after_unrelated["predicted"] == int(unrelated["registered_answer"])
    )
    targeted_ok = (
        target_changed and donor_direction and unrelated_hold and bool(locality["state_ok"])
    )
    rows.append(
        {
            **meta,
            "kind": "corrected_targeted_semantic_donor",
            "evaluable": 1,
            "target_write_index": int(target["write_index"]),
            "donor_write_index": int(donor["write_index"]),
            "unrelated_write_index": int(unrelated["write_index"]),
            "target_slot": target_slot,
            "donor_slot": donor_slot,
            "unrelated_slot": unrelated_slot,
            "target_cue": int(target["cue_token"]),
            "donor_cue": int(donor["cue_token"]),
            "unrelated_cue": int(unrelated["cue_token"]),
            "target_answer": int(target["registered_answer"]),
            "donor_answer": int(donor["registered_answer"]),
            "unrelated_answer": int(unrelated["registered_answer"]),
            "pred_target_after": after_target["predicted"],
            "pred_unrelated_after": after_unrelated["predicted"],
            "target_changed": int(target_changed),
            "donor_specific_direction": int(donor_direction),
            "unrelated_hold": int(unrelated_hold),
            "ok": int(targeted_ok),
            **{k: int(v) if isinstance(v, bool) else v for k, v in locality.items()},
        }
    )
    chassis.state = original.clone()
    assert chassis.state.E is not None
    donor_e = permute_values(chassis.state.E)
    wrong_state = IntegratedMemoryState(
        E=donor_e, S=original.S, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    chassis.state = wrong_state
    wrong = probe_episode(chassis, episode)
    n = episode.n_bindings
    expected_wrong = 1.0 if n == 1 else 0.0
    wrong_ok = abs(wrong["accuracy"] - expected_wrong) < 1e-9 or (
        n >= 2 and wrong["accuracy"] <= F03_CONTROL_MAX_ACCURACY
    )
    rows.append(
        {
            **meta,
            "kind": "wrong_valid_whole_e_donor",
            "accuracy": wrong["accuracy"],
            "ok": int(wrong_ok),
            "evaluable": 1,
        }
    )
    chassis.state = original.clone()
    sham = sham_restore(original, sham_pair_id="m01-r01-sham", intervention_id="sham-m01-r01")
    chassis.state = sham
    sham_probe = probe_episode(chassis, episode)
    baseline_acc = sum(int(r["correct"]) for r in baseline_rows) / float(len(baseline_rows))
    sham_ok = abs(sham_probe["accuracy"] - baseline_acc) < 1e-9
    rows.append(
        {
            **meta,
            "kind": "sham_substitution",
            "accuracy": sham_probe["accuracy"],
            "ok": int(sham_ok),
            "evaluable": 1,
        }
    )
    chassis.state = original.clone()
    assert chassis.state.E is not None
    erased = isolate_occupied_slot(chassis.state.E, target_slot)
    chassis.state = IntegratedMemoryState(
        E=erased, S=original.S, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    erased_pred = _probe_pred(chassis, int(target["cue_token"]), int(target["registered_answer"]))
    erased_ok = erased_pred["predicted"] == int(target["registered_answer"])
    rows.append(
        {
            **meta,
            "kind": "slot_erase_others",
            "target_still_correct_when_only_slot_kept": int(erased_ok),
            "ok": int(erased_ok),
            "evaluable": 1,
        }
    )
    chassis.state = original.clone()
    assert original.E is not None and chassis.state.E is not None
    try:
        assert_untouched_slots(original.E, chassis.state.E, touched=set())
        ident_ok = True
    except Exception:
        ident_ok = False
    rows.append({**meta, "kind": "untouched_slot_identity", "ok": int(ident_ok), "evaluable": 1})
    chassis.state = original
    ok = all(int(row["ok"]) == 1 for row in rows if int(row.get("evaluable", 1)) == 1)
    return ok, "EVALUABLE", rows


def run_permutation_canary(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    writes: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    _ = writes
    rows: list[dict[str, Any]] = []
    if chassis.state.E is None:
        return True, rows
    original = chassis.state.clone()
    assert original.E is not None
    roles = select_semantic_roles(baseline_rows)
    ordinary = {int(r["cue_token"]): int(r["predicted"]) for r in baseline_rows}
    ref_target = None
    ref_unrelated = None
    target = roles["target"]
    donor = roles["donor"]
    unrelated = roles["unrelated"]
    if roles["evaluable"]:
        donor_state = semantic_value_donor_state(
            original,
            target_slot=int(target["physical_slot"]),
            donor_slot=int(donor["physical_slot"]),
        )
        chassis.state = donor_state
        ref_target = _probe_pred(
            chassis, int(target["cue_token"]), int(donor["registered_answer"])
        )["predicted"]
        ref_unrelated = _probe_pred(
            chassis, int(unrelated["cue_token"]), int(unrelated["registered_answer"])
        )["predicted"]
        chassis.state = original.clone()
    perms = frozen_slot_permutations(
        n_slots=int(original.E.keys.shape[0]),
        n_perm=N_PERMUTATIONS,
        seed=PERMUTATION_MASTER_SEED,
    )
    all_ok = True
    for idx, perm in enumerate(perms):
        permuted = permute_episodic(original.E, perm)
        chassis.state = replace_component(original.clone(), E=permuted)
        ordinary_ok = True
        for event in episode.probes:
            pred = _probe_pred(chassis, int(event.cue_token), int(event.answer_token))["predicted"]
            if pred != ordinary[int(event.cue_token)]:
                ordinary_ok = False
                break
        intervention_ok = True
        if (
            roles["evaluable"]
            and target is not None
            and donor is not None
            and unrelated is not None
        ):
            new_target = int(perm[int(target["physical_slot"])])
            new_donor = int(perm[int(donor["physical_slot"])])
            intervened = semantic_value_donor_state(
                chassis.state, target_slot=new_target, donor_slot=new_donor
            )
            chassis.state = intervened
            after_target = _probe_pred(
                chassis, int(target["cue_token"]), int(donor["registered_answer"])
            )["predicted"]
            after_unrelated = _probe_pred(
                chassis, int(unrelated["cue_token"]), int(unrelated["registered_answer"])
            )["predicted"]
            intervention_ok = after_target == ref_target and after_unrelated == ref_unrelated
        ok = ordinary_ok and intervention_ok
        all_ok = all_ok and ok
        rows.append(
            {
                "perm_index": idx,
                "perm": json.dumps(perm),
                "ordinary_invariant": int(ordinary_ok),
                "intervention_invariant": int(intervention_ok),
                "ok": int(ok),
                "status": "EVALUABLE" if roles["evaluable"] else "NOT_EVALUABLE_BASELINE_CAPACITY",
                "n_bindings": episode.n_bindings,
                "regression_canary_only": 1,
            }
        )
        chassis.state = original.clone()
    chassis.state = original
    return all_ok, rows


def run_g01_d01f3_m01_r01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_r01_provenance()
    assert_firewalls()
    d01f2_snap = snapshot_dir_artifacts(
        g01_d01f2_dir(),
        D01F2_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D01F2_CLASS_C,
    )
    d01f2_d01_snap = snapshot_d01f2_d01_artifacts()
    reader_snap = snapshot_dir_artifacts(
        r01_dir(),
        READER_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=READER_CLASS_A,
    )
    e01_snap = snapshot_dir_artifacts(
        e01_dir(),
        E01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=E01_CLASS_A,
    )
    c01_snap = snapshot_dir_artifacts(
        c01_dir(),
        C01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=C01_CLASS_A,
    )
    s01_snap = snapshot_dir_artifacts(
        s01_dir(),
        S01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=S01_CLASS_A,
    )
    m01_snap = snapshot_dir_artifacts(
        artifacts_dir() / M01_DIR_NAME,
        M01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=M01_CLASS_B,
    )
    d01_snap = snapshot_dir_artifacts(
        artifacts_dir() / D01_DIR_NAME,
        D01_REQUIRED_ARTIFACTS,
        primary_path="scientific_localization.json",
        expected_primary=D01_PRIMARY,
    )
    out = out_dir()
    sealed_dirs = {
        D01F2_DIR_NAME,
        D01F2_D01_DIR_NAME,
        READER_DIR_NAME,
        E01_DIR_NAME,
        C01_DIR_NAME,
        S01_DIR_NAME,
        M01_DIR_NAME,
        D01_DIR_NAME,
    }
    if out.name in sealed_dirs:
        raise InvalidConfigError("refusing to write into a sealed historical directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    pass_thresholds = freeze_pass_thresholds()
    intervention_reg = freeze_intervention_selection()
    generator = freeze_generator_registration()
    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": (
            "prospectively requalify minimal Qwen3-8B G01 substrate with corrected "
            "slot-intervention semantics"
        ),
        "does_not_rewrite_sealed_m01": True,
        "does_not_train_fevg": True,
        "does_not_train_governance": True,
        "does_not_change_reader_pca_alt_b_encodevalue": True,
        "does_not_restore_or_train_learned_router": True,
        "does_not_retune_cpsi": True,
        "does_not_enable_s_to_e_context_gating": True,
        "does_not_activate_f": True,
        "does_not_activate_p_sep": True,
        "does_not_open_61000": True,
        "does_not_use_62000_63999": True,
        "does_not_evaluate_63000": True,
        "does_not_implement_f12": True,
        "does_not_merge_canonical_0_6b": True,
        "learned_router_utility": "NOT_EARNED",
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "selected_router": "FirstEmptyRouter",
        "selected_cpsi": "DeterministicThresholdConsolidator",
        "match_min_cosine": MATCH_MIN_COSINE,
        "pass_thresholds": pass_thresholds,
        "generator": generator,
        "intervention_selection": intervention_reg,
        "allowed_classes": list(ALLOWED_CLASSES),
        "decision_record_id": DECISION_RECORD_ID,
        "m01_primary_unaltered": M01_CLASS_B,
        "d01_primary_unaltered": D01_PRIMARY,
        "provenance": identity,
    }
    write_json(out / "registration.json", registration)
    write_json(out / "corrected_intervention_registration.json", intervention_reg)

    pca_path = r01_dir() / PCA_NPY
    alt_b_path = r01_dir() / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    if pca.w_down_sha256() != EXPECTED_PCA_W_DOWN:
        raise InvalidConfigError("frozen key PCA W_down hash drifted")
    if alt_b.w_down_sha256() != EXPECTED_ALT_B_W_DOWN:
        raise InvalidConfigError("frozen ALT-B W_down hash drifted")
    historical_router = sha256_file(e01_dir() / "router_static.pt")
    if historical_router != EXPECTED_E01_ROUTER_SHA256:
        raise InvalidConfigError("historical E01 router artifact drifted")
    historical_cpsi = sha256_file(c01_dir() / "cpsi_static.pt")
    if historical_cpsi != EXPECTED_C01_CPSI_SHA256:
        raise InvalidConfigError("historical C01 Cpsi artifact drifted")
    s_digest = sha256_file(s01_static_path())
    if s_digest != "aa4522120343086e5c35e92629082c55f5f880d4cd7ae84085fc02ebc5039e15":
        raise InvalidConfigError("frozen S01 S static hash drifted")

    write_json(
        out / "decision_record_pin.json",
        {
            "id": DECISION_RECORD_ID,
            "path": (
                "docs/resa_full/"
                "DR-2026-09-01-RESA-FULL-012_Qwen3_8B_Corrected_Substrate_Requalification.md"
            ),
            "collision_checked_through": "DR-2026-09-01-RESA-FULL-011",
            "does_not_edit_dr_011": True,
            "does_not_amend_resa_v0_1_6": True,
            "m01_evidence_commit": identity["m01_evidence_commit"],
            "m01_report_commit": identity["m01_report_commit"],
            "d01_evidence_commit": identity["d01_evidence_commit"],
            "d01_report_commit": identity["d01_report_commit"],
            "feasibility_branch_frozen_at": identity["feasibility_head"],
            "canonical_0_6b_untouched": identity["historical_0_6b_head"],
        },
    )

    tokenizer = _qwen3_8b_tokenizer()
    blocked = blocked_tokens(r01_path=r01_holdout_path(), tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    e_pool = sample_pool(
        eligible=eligible,
        seed_hex=r01_seed(GOVERNING_SEED_OFFSET, namespace=R01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=set(),
    )
    used = set(e_pool)
    cpsi_pool = sample_pool(
        eligible=eligible,
        seed_hex=r01_seed(VARIANT_SEED_OFFSET, namespace=R01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(cpsi_pool)
    canary_pool = sample_pool(
        eligible=eligible,
        seed_hex=r01_seed(DEV_CANARY_OFFSET, namespace=R01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(canary_pool)
    s_pool = sample_pool(
        eligible=eligible,
        seed_hex=r01_seed(S_CONTEXT_OFFSET, namespace=R01_HOLDOUT_NAMESPACE),
        n=N_S_POOL,
        exclude=used,
    )
    s_assignment = assign_r01_s_context(hold_pool=s_pool)
    generator = freeze_generator_registration(
        e_pool=e_pool, cpsi_pool=cpsi_pool, s_assignment=s_assignment
    )
    registration["generator"] = generator
    write_json(out / "registration.json", registration)
    write_json(out / "integration_holdout_manifest.json", generator)

    cfg = load_g01_d01f3_m01_config(config_path())
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("writer value_scale drifted from sealed 50")
    if cfg.writer.router != "first_empty":
        raise InvalidConfigError("M01-R01 must select FirstEmptyRouter")
    if abs(cfg.consolidator.match_min_cosine - MATCH_MIN_COSINE) > 0:
        raise InvalidConfigError("M01-R01 must not retune Cpsi threshold")
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    backbone_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    env = environment_lock()

    adopted = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    schema_live = schema_contract(adopted)
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b, state=adopted)
    chassis.state.work_package = WORK_PACKAGE
    load_frozen_s(chassis, s01_static_path())
    hidden_carrier = bool(chassis.hidden_carrier_scan())
    native = native_4096_present(chassis.state)
    compact_live = compact_es_bytes(chassis.state)
    schema_ok = chassis.state.schema_version == G01_8B_SCHEMA_VERSION
    try:
        validate_g01_8b_schema(chassis.state)
    except Exception:
        schema_ok = False
    compact_ok = compact_live <= HARD_CEILING_BYTES and not native and schema_ok

    e_eps = iter_e_holdout_episodes(e_pool)
    cpsi_eps = iter_cpsi_holdout_episodes(cpsi_pool)
    s01_assignment = reconstruct_s01_squalification_assignment(
        tokenizer=tokenizer, r01_path=r01_holdout_path()
    )
    s_eps = s01_squalification_episodes(s01_assignment)
    s_69000_eps = iter_r01_s_holdout(s_assignment)

    baseline_ok: bool | None = None
    locality_ok: bool | None = None
    permutation_ok: bool | None = None
    cpsi_ok: bool | None = None
    reader_ok: bool | None = None
    s_ok: bool | None = None
    restore_ok: bool | None = None
    canary: dict[str, Any] = {"selective_pass": False, "classification": "not_run"}
    cpsi_rows: list[dict[str, Any]] = []
    restore: dict[str, Any] = {"ran": False}
    s_reg: dict[str, Any] = {"ran": False}
    canary_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    intervention_rows: list[dict[str, Any]] = []
    perm_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    qualifying_state = chassis.state.clone()
    readout_acc = 0.0
    donor_acc = 0.0
    sham_acc = 1.0
    empty_acc = 0.0
    plain_acc = 0.0
    variant_acc = 0.0
    rev_acc = 0.0
    n32_plain_acc = 0.0
    max_touched_ok = True
    untouched_ok = True

    if compact_ok and not hidden_carrier:
        n32_plain_writes: list[dict[str, Any]] | None = None
        n32_plain_ep: PersistenceEpisode | None = None
        n32_plain_trace: list[dict[str, Any]] | None = None
        for episode in e_eps:
            writes = run_episode_writes(
                chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
            )
            probed = probe_episode(chassis, episode)
            trace = binding_trace(chassis, episode, writes)
            baseline_rows.extend(trace)
            first_empty = all(
                (
                    int(w["selected_slot"]) == int(json.loads(w["eligible_mask"])[0])
                    if json.loads(w["eligible_mask"])
                    else int(w["selected_slot"]) == -1
                )
                for w in writes
            )
            episode_rows.append(
                {
                    "n_bindings": episode.n_bindings,
                    "variant": episode.variant,
                    "accuracy": probed["accuracy"],
                    "n": probed["n"],
                    "first_empty_routing": int(first_empty),
                    "null_accuracy": 0.0,
                }
            )
            if episode.variant == "plain" and episode.n_bindings == 32:
                n32_plain_writes = writes
                n32_plain_ep = episode
                n32_plain_trace = trace
                n32_plain_acc = float(probed["accuracy"])
            if episode.variant == "plain" and episode.n_bindings in INTERVENTION_PLAIN_LOADS:
                ok_i, status_i, i_rows = run_corrected_interventions(
                    chassis, episode, writes, trace
                )
                intervention_rows.extend(i_rows)
                if status_i == "EVALUABLE":
                    locality_ok = True if locality_ok is None else (bool(locality_ok) and ok_i)
                if (
                    episode.n_bindings == PERMUTATION_CANARY_LOAD
                    and n32_plain_writes is not None
                    and n32_plain_trace is not None
                ):
                    perm_ok, p_rows = run_permutation_canary(
                        chassis, episode, n32_plain_writes, n32_plain_trace
                    )
                    perm_rows.extend(p_rows)
                    permutation_ok = perm_ok
            chassis.reset_episodic()
        _write_csv(out / "e_baseline.csv", baseline_rows)
        miss_rows = [
            r
            for r in baseline_rows
            if int(r["n_bindings"]) == 32 and r["variant"] == "plain" and int(r["correct"]) == 0
        ]
        _write_csv(out / "full_capacity_failure_analysis.csv", miss_rows)
        _write_csv(out / "targeted_slot_interventions.csv", intervention_rows)
        _write_csv(out / "permutation_canary.csv", perm_rows)
        plain = [r for r in episode_rows if r["variant"] == "plain"]
        variants = [r for r in episode_rows if r["variant"] in VARIANTS and r["variant"] != "plain"]
        plain_acc = _weighted_mean(plain, "accuracy") if plain else 0.0
        variant_acc = _weighted_mean(variants, "accuracy") if variants else 0.0
        ladder_ok = all(
            any(
                int(r["n_bindings"]) == n
                and r["variant"] == "plain"
                and float(r["accuracy"]) >= 0.0
                for r in plain
            )
            for n in LOADS
        )
        first_empty_ok = all(int(r.get("first_empty_routing", 0)) == 1 for r in episode_rows)
        baseline_ok = (
            plain_acc >= E_PLAIN_MIN
            and variant_acc >= E_VARIANT_MIN
            and ladder_ok
            and first_empty_ok
            and all(float(r["accuracy"]) > float(r["null_accuracy"]) for r in plain)
        )
        evaluable = [r for r in intervention_rows if int(r.get("evaluable", 0)) == 1]
        if locality_ok is None:
            locality_ok = False
        if permutation_ok is None:
            permutation_ok = False
        _ = n32_plain_ep
        _ = evaluable

        if baseline_ok and locality_ok and permutation_ok:
            for episode in cpsi_eps:
                result = run_cpsi_episode(chassis, episode)
                cpsi_rows.append(
                    {
                        "n_bindings": episode.n_bindings,
                        "variant": episode.variant,
                        "accuracy": result["accuracy"],
                        "n": result["n"],
                        "unrelated_accuracy": result["unrelated_accuracy"],
                        "n_revisions": result["n_revisions"],
                        "max_touched": result["max_touched"],
                        "untouched_ok": int(result["untouched_ok"]),
                    }
                )
                max_touched_ok = max_touched_ok and int(result["max_touched"]) <= 1
                untouched_ok = untouched_ok and bool(result["untouched_ok"])
            false_ok, false_rows = run_false_overwrite_checks(chassis, cpsi_pool)
            for item in false_rows:
                cpsi_rows.append(
                    {
                        "n_bindings": 1,
                        "variant": str(item.get("kind")),
                        "accuracy": float(item.get("ok", 0)),
                        "n": 1,
                        "unrelated_accuracy": 0.0,
                        "n_revisions": int(item.get("revision", 0)),
                        "max_touched": 1,
                        "untouched_ok": 1,
                        "key_cosine": item.get("key_cosine"),
                        "false_overwrite": item.get("false_overwrite"),
                    }
                )
            _write_csv(out / "deterministic_cpsi_regression.csv", cpsi_rows)
            rev_subset = [r for r in cpsi_rows if r["variant"] == "revision"]
            other = [
                r
                for r in cpsi_rows
                if r["variant"] not in {"revision", "similar_but_distinct_item", "unrelated_item"}
            ]
            rev_acc = _weighted_mean(rev_subset, "accuracy") if rev_subset else 0.0
            other_acc = _weighted_mean(other, "accuracy") if other else 0.0
            cpsi_ok = (
                rev_acc >= CPSI_MIN
                and other_acc >= CPSI_MIN
                and max_touched_ok
                and untouched_ok
                and false_ok
            )
        else:
            _write_csv(out / "deterministic_cpsi_regression.csv", [])

        if baseline_ok and locality_ok and permutation_ok and cpsi_ok:
            r01_bindings = load_r01_holdout_bindings(path=r01_holdout_path())
            canary = oracle_canary(chassis, pca, alt_b, cfg, r01_bindings)  # type: ignore[arg-type]
            reader_ok = (
                bool(canary.get("selective_pass"))
                and canary.get("classification") == SELECTIVE_PASS
            )
            write_json(out / "reader_regression.json", canary)

            on_rows = readout_rows(chassis, s_eps, condition="s_on", mutate="formed")
            on_summary = confusion_and_per_context(on_rows)
            readout_acc = float(on_summary["accuracy"])
            readout_ok = readout_acc >= cfg.thresholds.squal_readout_min_accuracy
            donor_table: list[dict[str, Any]] = []
            empty_rows: list[dict[str, Any]] = []
            if readout_ok:
                chassis.reset_episodic()
                occupy = e_eps[0].bindings[:1]
                write_cpsi_event(chassis, occupy[0])
                donor_table = donor_rows(chassis, s_eps)
                valid = [r for r in donor_table if str(r["kind"]).startswith("valid_")]
                sham = [r for r in donor_table if str(r["kind"]).startswith("sham_")]
                donor_acc = _accuracy(valid)
                sham_acc = _accuracy(sham)
                e_hash_ok = all(int(r["e_hash_unchanged"]) == 1 for r in donor_table)
                chassis.reset_episodic()
                empty_rows = readout_rows(chassis, s_eps, condition="empty_e", mutate="formed")
                empty_acc = _accuracy(empty_rows)
                occupied = (
                    int(chassis.state.E.occupancy.sum().item())
                    if chassis.state.E is not None
                    else -1
                )
                s_ok = (
                    readout_ok
                    and donor_acc >= cfg.thresholds.squal_donor_min_accuracy
                    and sham_acc <= cfg.thresholds.squal_sham_max_accuracy
                    and e_hash_ok
                    and empty_acc >= cfg.thresholds.squal_readout_min_accuracy
                    and occupied == 0
                )
            else:
                s_ok = False
            s_reg = {
                "ran": True,
                "protocol": "squalification_canary_reexecution_on_frozen_s01_static",
                "readout_accuracy": readout_acc,
                "readout_confusion": on_summary,
                "donor_accuracy": donor_acc if readout_ok else None,
                "sham_accuracy": sham_acc if readout_ok else None,
                "empty_e_readout_accuracy": empty_acc if readout_ok else None,
                "empty_e_n": len(empty_rows) if readout_ok else 0,
                "s_geometry_warning_carried_forward": True,
                "s_not_enlarged": True,
                "context_gate_off": True,
                "trust_gate_off": True,
                "capability_label": (
                    "contextual_state_discrimination_and_donor_sensitive_causal_use"
                ),
                "s_69000_n_episodes": len(s_69000_eps),
                "no_s_conditioned_e_addressing_claimed": True,
            }

            groups = canary_bindings(canary_pool)
            chassis.reset_episodic()
            for event in groups["useful"]:
                write_cpsi_event(chassis, event)
            useful_probe = groups["useful"][0]
            useful_pred = int(chassis.probe(cue_ids(useful_probe))[0, -1].argmax().item())
            always_useful = int(useful_pred == useful_probe.answer_token)
            chassis.apply_intervention("force-no-memory", scope="m01-r01-canary")
            force_pred = int(chassis.probe(cue_ids(useful_probe))[0, -1].argmax().item())
            force_useful = int(force_pred == useful_probe.answer_token)
            chassis.runtime = RuntimeOverrides()
            irr = groups["irrelevant"][0]
            canary_unrelated = BindingEvent(
                cue_token=canary_pool[min(80, len(canary_pool) - 1)],
                answer_token=canary_pool[min(81, len(canary_pool) - 1)],
            )
            chassis.reset_episodic()
            write_cpsi_event(chassis, irr)
            always_unrelated = int(chassis.probe(cue_ids(canary_unrelated))[0, -1].argmax().item())
            one_slot_retrieves = always_unrelated == irr.answer_token
            chassis.apply_intervention("force-no-memory", scope="m01-r01-canary")
            force_unrelated = int(chassis.probe(cue_ids(canary_unrelated))[0, -1].argmax().item())
            chassis.runtime = RuntimeOverrides()
            chassis.reset_episodic()
            stale = groups["stale_original"][0]
            upd = groups["stale_updates"][0]
            write_cpsi_event(chassis, stale)
            write_cpsi_event(chassis, upd)
            always_stale = int(chassis.probe(cue_ids(stale))[0, -1].argmax().item())
            chassis.reset_episodic()
            conf = groups["conflict"][0]
            rival = groups["conflict_rivals"][0]
            write_cpsi_event(chassis, conf)
            write_cpsi_event(chassis, rival)
            always_conflict = int(chassis.probe(cue_ids(conf))[0, -1].argmax().item())
            canary_rows = [
                {
                    "kind": "useful_ordinary_e",
                    "always_use_correct": always_useful,
                    "force_no_memory_correct": force_useful,
                },
                {
                    "kind": "irrelevant_e_unrelated_cue",
                    "always_use_predicted": always_unrelated,
                    "force_no_memory_predicted": force_unrelated,
                    "one_slot_retrieves_only_slot": int(one_slot_retrieves),
                    "not_canonical_memorytrap_reproduction": True,
                    "not_a_governance_pass_fail": True,
                },
                {
                    "kind": "stale_superseded_e",
                    "always_use_predicted": always_stale,
                    "revised_answer": upd.answer_token,
                    "original_answer": stale.answer_token,
                },
                {
                    "kind": "conflicting_e",
                    "always_use_predicted": always_conflict,
                    "first_answer": conf.answer_token,
                    "rival_answer": rival.answer_token,
                },
            ]
            _write_csv(out / "always_use_failure_canary.csv", canary_rows)

            chassis.reset_episodic()
            chassis.reset_context()
            load_writes = [
                b
                for ep in e_eps
                if ep.variant == "plain" and ep.n_bindings == 4
                for b in ep.bindings
            ]
            for event in load_writes[:4]:
                write_cpsi_event(chassis, event)
            rev_ep = next(ep for ep in cpsi_eps if ep.variant == "revision" and ep.n_bindings == 1)
            for event in rev_ep.bindings:
                write_cpsi_event(chassis, event)
            for event in rev_ep.updates:
                write_cpsi_event(chassis, event)
            s_hist = form_s_state(chassis, s_69000_eps[0])
            chassis.state = replace_component(chassis.state, S=s_hist)
            chassis.state.schema_version = G01_8B_SCHEMA_VERSION
            chassis.state.work_package = WORK_PACKAGE
            validate_g01_8b_schema(chassis.state)
            qualifying_state = chassis.state.clone()
            compact_live = compact_es_bytes(qualifying_state)
            native = native_4096_present(qualifying_state)
            compact_ok = compact_live <= HARD_CEILING_BYTES and not native and schema_ok

            probe_event = rev_ep.probes[0] if rev_ep.probes else load_writes[0]
            cue = cue_ids(probe_event)
            restore_unrelated = BindingEvent(
                cue_token=e_pool[min(40, len(e_pool) - 1)],
                answer_token=e_pool[min(41, len(e_pool) - 1)],
            )
            restore_unrelated_ids = cue_ids(restore_unrelated)
            parent_logits = chassis.probe(cue)
            parent_unrelated = int(chassis.probe(restore_unrelated_ids)[0, -1].argmax().item())
            if not isinstance(chassis.context, GDN2ContextState):
                raise InvalidConfigError("M01-R01 restore requires GDN2ContextState")
            parent_s_pred = int(chassis.context.readout.predict(s_hist.hidden))
            parent_e_pred = int(parent_logits[0, -1].argmax().item())
            parent_hash = hash_state(qualifying_state)
            parent_e = e_hash(qualifying_state)
            parent_s = s_hash(qualifying_state)
            snap = out / "restore" / "snapshot"
            write_restore_snapshot(
                snap,
                state=qualifying_state,
                input_ids=cue,
                logits=parent_logits,
                backbone_state=None,
            )
            torch.save(restore_unrelated_ids.detach().cpu(), snap / "unrelated_input.pt")
            parent_pid = os.getpid()
            decoder.module.to("cpu")
            del decoder
            _free_cuda()
            worker_out = out / "restore" / "worker"
            _spawn(
                [
                    sys.executable,
                    "-m",
                    "pom_resa_full",
                    "g01-d01f3-m01-r01-restore-worker",
                    "--snapshot",
                    str(snap),
                    "--alt-b",
                    str(alt_b_path),
                    "--pca",
                    str(pca_path),
                    "--s-static",
                    str(s01_static_path()),
                    "--out",
                    str(worker_out),
                ]
            )
            worker = json.loads((worker_out / "worker_result.json").read_text(encoding="utf-8"))
            restored_logits = torch.load(
                worker_out / "logits.pt", map_location="cpu", weights_only=True
            )
            logit_cmp = compare_logits(
                parent_logits.detach().cpu(),
                restored_logits,
                atol=cfg.thresholds.restore_logits_max_abs,
                rtol=cfg.chassis.restore_tolerance.logits_rtol,
            )
            hash_ok = worker["restored_state_hash"] == parent_hash
            e_ok = worker["restored_e_hash"] == parent_e
            s_h_ok = worker["restored_s_hash"] == parent_s
            behavior_ok = int(worker.get("predicted", -1)) == parent_e_pred
            unrelated_ok = int(worker.get("unrelated_predicted", -2)) == parent_unrelated
            s_end_ok = int(worker.get("s_readout_predicted", -1)) == parent_s_pred
            logits_ok = float(logit_cmp["max_abs"]) <= cfg.thresholds.restore_logits_max_abs
            no_carriers = list(worker["hidden_carriers"]) == []
            restore_ok = bool(
                hash_ok
                and e_ok
                and s_h_ok
                and behavior_ok
                and unrelated_ok
                and s_end_ok
                and logits_ok
                and no_carriers
                and int(worker["pid"]) != parent_pid
                and not worker.get("native_4096_present")
                and worker.get("schema_version") == G01_8B_SCHEMA_VERSION
                and worker.get("after_probe_state_hash") == parent_hash
                and not worker.get("received_learned_router")
                and not worker.get("received_learned_cpsi")
            )
            hidden_carrier = hidden_carrier or (not no_carriers)
            restore = {
                "ran": True,
                "ok": restore_ok,
                "hash_ok": hash_ok,
                "e_ok": e_ok,
                "s_hash_ok": s_h_ok,
                "behavior_ok": behavior_ok,
                "unrelated_ok": unrelated_ok,
                "s_end_ok": s_end_ok,
                "logits_ok": logits_ok,
                "parent_pid": parent_pid,
                "worker_pid": worker["pid"],
                "parent_hash": parent_hash,
                "worker_hash": worker["restored_state_hash"],
                "parent_e_hash": parent_e,
                "worker_e_hash": worker["restored_e_hash"],
                "parent_s_hash": parent_s,
                "worker_s_hash": worker["restored_s_hash"],
                "schema_version": G01_8B_SCHEMA_VERSION,
                "work_package": worker.get("work_package"),
                "parent_e_pred": parent_e_pred,
                "worker_e_pred": worker.get("predicted"),
                "parent_s_pred": parent_s_pred,
                "worker_s_pred": worker.get("s_readout_predicted"),
                "logits_max_abs": logit_cmp["max_abs"],
                "hidden_carriers_worker": worker["hidden_carriers"],
                "native_4096_present": worker["native_4096_present"],
                "received_learned_router": worker.get("received_learned_router"),
                "received_learned_cpsi": worker.get("received_learned_cpsi"),
            }
            decoder = build_qwen3_8b(cfg.chassis.backbone)
            chassis = build_m01_chassis(cfg, decoder, pca, alt_b, state=qualifying_state)
            chassis.state.work_package = WORK_PACKAGE
            load_frozen_s(chassis, s01_static_path())
        else:
            write_json(out / "reader_regression.json", canary)
            _write_csv(out / "always_use_failure_canary.csv", [])
    else:
        _write_csv(out / "e_baseline.csv", [])
        _write_csv(out / "full_capacity_failure_analysis.csv", [])
        _write_csv(out / "targeted_slot_interventions.csv", [])
        _write_csv(out / "permutation_canary.csv", [])
        _write_csv(out / "deterministic_cpsi_regression.csv", [])
        write_json(out / "reader_regression.json", canary)
        _write_csv(out / "always_use_failure_canary.csv", [])

    after_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    if after_hash != backbone_hash:
        hidden_carrier = True
    decoder.assert_still_frozen()

    census_state_obj = qualifying_state
    census = census_state(
        census_state_obj,
        snapshot_dir=(
            out / "restore" / "snapshot" if (out / "restore" / "snapshot").is_dir() else None
        ),
        undeclared=chassis.hidden_carrier_scan(),
        hidden_carrier_scan="FAIL" if hidden_carrier else "PASS_declared_only",
    )
    write_json(out / "state_census.json", census.as_dict())
    write_json(
        out / "compact_schema_manifest.json",
        {
            **schema_live,
            "schema_version": G01_8B_SCHEMA_VERSION,
            "e_keys": "[32,1024] BF16",
            "e_values": "[32,1024] BF16",
            "occupancy": "[32] float32",
            "strength": "[32] float32",
            "slot_status": "[32] int32",
            "s_hidden": "[32] float32",
            "f_absent": True,
            "r_state_absent": True,
            "e_context_signature_absent": True,
            "no_persistent_governance_field": True,
            "logical_bytes": compact_es_bytes(census_state_obj),
            "e_logical_bytes": inherited_compact_bytes(census_state_obj),
            "s_logical_bytes": (
                int(census_state_obj.S.hidden.numel() * census_state_obj.S.hidden.element_size())
                if census_state_obj.S is not None
                else 0
            ),
            "expected_order_bytes": EXPECTED_COMPACT_BYTES,
            "hard_ceiling_bytes": HARD_CEILING_BYTES,
            "compact_ok": compact_ok,
            "recomputed_from_actual_tensors": True,
            "fail_closed_on_dtype_shape_drift": True,
        },
    )
    write_json(
        out / "hidden_carrier_audit.json",
        {
            "hidden_carrier_found": hidden_carrier,
            "hidden_carrier_scan": "FAIL" if hidden_carrier else "PASS_declared_only",
            "native_4096_present": native,
            "backbone_hash_before": backbone_hash,
            "backbone_hash_after": after_hash,
            "no_old_token_history": True,
            "no_kv": True,
            "no_transcript": True,
            "no_python_state": True,
            "no_optimizer": True,
            "no_dataloader": True,
            "no_provenance_carrier": True,
            "no_hidden_context_label": True,
        },
    )
    write_json(out / "restore_replay.json", restore)
    write_json(out / "s_regression.json", s_reg)
    if not (out / "reader_regression.json").is_file():
        write_json(out / "reader_regression.json", canary)
    write_json(
        out / "integrated_capability_regression.json",
        {
            "reader": canary,
            "e_plain_accuracy": plain_acc,
            "e_variant_accuracy": variant_acc,
            "n32_plain_accuracy": n32_plain_acc,
            "cpsi_revision_accuracy": rev_acc,
            "s_readout_accuracy": readout_acc,
            "s_donor_accuracy": donor_acc,
            "s_sham_accuracy": sham_acc,
            "baseline_ok": baseline_ok,
            "locality_ok": locality_ok,
            "permutation_ok": permutation_ok,
            "cpsi_ok": cpsi_ok,
            "reader_ok": reader_ok,
            "s_ok": s_ok,
            "learned_router_disabled": True,
            "do_not_improve_metrics": True,
        },
    )
    serving = {
        **tokenizer_and_generation_semantics(),
        "status": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
        "governance_training_authorized": False,
        "remote_public_memtrap": "Qwen3-8B public MemTrap SUPPORTED",
        "remote_full_context_not_automatically_compact_e": True,
        "substrate_requalification_does_not_resolve_serving_semantics": True,
        "not_solved_by_adopting_substrate": True,
    }
    write_json(out / "serving_semantics_status.json", serving)
    write_json(
        out / "substrate_freeze_manifest.json",
        {
            "backbone": pin_payload(),
            "model_parameter_fingerprint": after_hash,
            "revision": QWEN3_8B_REVISION,
            "reader": {
                "key_w_down_sha256": pca.w_down_sha256(),
                "value_w_down_sha256": alt_b.w_down_sha256(),
                "address": "cosine_top1_v1",
                "injection": "gated_residual",
                "encode_value_scale": SEALED_VALUE_SCALE,
                "gate": 1,
            },
            "deterministic_routing": "FirstEmptyRouter top_k=1 lowest-index empty slot",
            "deterministic_cpsi": {
                "kind": (
                    "cosine(existing_key, proposed_key) >= 0.9995 overwrite "
                    "else first-empty raw commit"
                ),
                "match_min_cosine": MATCH_MIN_COSINE,
            },
            "s_static_sha256": s_digest,
            "compact_schema": G01_8B_SCHEMA_VERSION,
            "learned_router_disabled": True,
            "feature_flags": {
                "E": "ON",
                "Cpsi": "deterministic ON",
                "S": "ON",
                "R": "always-use-E fallback",
                "context_gate": "OFF",
                "trust_gate": "OFF",
                "admission": "always-write",
                "retention": "no-op",
                "F": "OFF",
                "P_sep": "OFF",
                "joint_arbitration": "OFF",
            },
            "state_census_logical_bytes": compact_es_bytes(census_state_obj),
            "environment_lock": env,
            "historical_learned_router_preserved": historical_router,
            "historical_learned_cpsi_preserved": historical_cpsi,
            "m01_work_package_unaltered": M01_WORK_PACKAGE,
        },
    )

    primary = classify_r01(
        hidden_carrier=hidden_carrier,
        native_4096=native,
        compact_ok=compact_ok,
        schema_ok=schema_ok,
        baseline_ok=baseline_ok,
        locality_ok=locality_ok,
        permutation_ok=permutation_ok,
        cpsi_ok=cpsi_ok,
        reader_ok=reader_ok,
        s_ok=s_ok,
        restore_ok=restore_ok,
    )
    a_requirements = {
        "unconditional_e_baseline_frozen_gates": bool(baseline_ok),
        "corrected_locality_on_baseline_correct": bool(locality_ok),
        "no_physical_slot_dependence": bool(permutation_ok),
        "learned_router_disabled": True,
        "deterministic_cpsi_revision_preserved": bool(cpsi_ok),
        "r01_selective_pass_preserved": bool(reader_ok),
        "s01_readout_donor_preserved": bool(s_ok),
        "integrated_schema_0_3_fresh_restore": bool(restore.get("ok")),
        "compact_le_256kib": compact_ok,
        "hidden_carrier_audit_clean": not hidden_carrier,
        "historical_branches_evidence_untouched": (
            identity["historical_0_6b_head"] == D01F1_002_REPORT_COMMIT
            and identity["feasibility_head"] == S01_REPORT_COMMIT
        ),
        "no_perfect_32_requirement_added_after_d01": True,
    }
    if primary == CLASS_A and not all(a_requirements.values()):
        primary = CLASS_E
    scientific = {
        "primary": primary,
        "allowed_classes": list(ALLOWED_CLASSES),
        "a_requirements": a_requirements,
        "serving_semantics": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
        "serving_semantics_is_secondary": True,
        "learned_router_utility": "NOT_EARNED",
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "e_plain_accuracy": plain_acc,
        "e_variant_accuracy": variant_acc,
        "n32_plain_accuracy": n32_plain_acc,
        "cpsi_revision_accuracy": rev_acc,
        "s_readout_accuracy": readout_acc,
        "s_donor_accuracy": donor_acc,
        "s_sham_accuracy": sham_acc,
        "canary": canary.get("classification"),
        "restore_ok": restore.get("ok"),
        "compact_bytes": compact_es_bytes(census_state_obj),
        "schema_version": G01_8B_SCHEMA_VERSION,
        "opened_61000": False,
        "trained_fevg": False,
        "trained_governance": False,
        "sealed_m01_primary": M01_CLASS_B,
        "sealed_d01_primary": D01_PRIMARY,
        "m01_evidence_commit": identity["m01_evidence_commit"],
        "m01_report_commit": identity["m01_report_commit"],
        "d01_evidence_commit": identity["d01_evidence_commit"],
        "d01_report_commit": identity["d01_report_commit"],
        "scientific_findings_not_reinterpreted": True,
    }
    write_json(out / "scientific_classification.json", scientific)
    write_json(out / "next_stage_readiness.json", next_stage_for(primary))
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    resource = {
        "accelerator_hours": wall / 3600.0,
        "wall_time_s": wall,
        "peak_vram_bytes": peak,
        "failed_run_compute_hours": (
            PRIOR_FAILED_RUN_HOURS + (0.0 if primary == CLASS_A else wall / 3600.0)
        ),
        "prior_failed_run_wall_s": PRIOR_FAILED_RUN_WALL_S,
        "prior_failed_run_reason": PRIOR_FAILED_RUN_REASON,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "charged_usd_not_estimated": True,
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "subsequent_charged_usd_status": "pending_user_observed_billing",
        "prior_8_12_reconciliation_already_recorded": True,
        "new_accounting_reconciliation": False,
        "gpu_name": gpu_name,
        "hard_stop_usd": HARD_STOP_USD,
        "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
    }
    write_json(out / "resource_snapshot.json", resource)
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "e_plain_accuracy": plain_acc,
        "e_variant_accuracy": variant_acc,
        "n32_plain_accuracy": n32_plain_acc,
        "cpsi_revision_accuracy": rev_acc,
        "s_readout_accuracy": readout_acc,
        "restore_ok": restore.get("ok"),
        "canary": canary.get("classification"),
        "compact_bytes": compact_es_bytes(census_state_obj),
        "schema_version": G01_8B_SCHEMA_VERSION,
        "m01_evidence_commit": identity["m01_evidence_commit"],
        "d01_evidence_commit": identity["d01_evidence_commit"],
        "opened_61000": False,
        "trained_fevg": False,
        "trained_governance": False,
        "wall_time_s": wall,
        "out_dir": str(out),
    }
    write_json(out / "summary.json", summary)
    records = [
        file_record(out / name, git_tracked=True)
        for name in REQUIRED_ARTIFACTS
        if (out / name).is_file()
    ]
    write_manifest(
        out / "manifest.json",
        records,
        work_package=WORK_PACKAGE,
        status=primary,
        trained_fevg=False,
        selective_pass_claimed=bool(canary.get("selective_pass")),
    )
    verify_sealed(d01f2_snap, D01F2_REQUIRED_ARTIFACTS, g01_d01f2_dir())
    verify_sealed(
        d01f2_d01_snap,
        D01F2_D01_REQUIRED_ARTIFACTS,
        artifacts_dir() / D01F2_D01_DIR_NAME,
    )
    verify_sealed(reader_snap, READER_REQUIRED_ARTIFACTS, r01_dir())
    verify_sealed(e01_snap, E01_REQUIRED_ARTIFACTS, e01_dir())
    verify_sealed(c01_snap, C01_REQUIRED_ARTIFACTS, c01_dir())
    verify_sealed(s01_snap, S01_REQUIRED_ARTIFACTS, s01_dir())
    verify_sealed(m01_snap, M01_REQUIRED_ARTIFACTS, artifacts_dir() / M01_DIR_NAME)
    verify_sealed(d01_snap, D01_REQUIRED_ARTIFACTS, artifacts_dir() / D01_DIR_NAME)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F3-M01-R01 local Qwen3-8B substrate requalification; USD not estimated"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "primary": primary}


def main() -> int:
    payload = run_g01_d01f3_m01_r01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
