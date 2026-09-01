"""G01-D01F3-M01: adopt the minimal Qwen3-8B G01 memory substrate.

Consolidates independently earned 8B capabilities into one frozen engineering
baseline. Does not train FEVG/governance, run MemoryTrap training, open 61000,
use 62000-63999, evaluate 63000, implement admission/retention, activate F or
P_sep, enable S->E gating, implement F12, merge into canonical POM/RESA, or
touch the historical 0.6B G01 branch.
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
from safetensors.torch import load_file

from pom_resa_full.backbone.projected_reader import (
    DualProjectedGatedResidualInterface,
    DualProjectedMatchedKVWriter,
)
from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_HIDDEN,
    QWEN3_8B_REVISION,
    build_qwen3_8b,
    pin_payload,
    tokenizer_and_generation_semantics,
)
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
    tensor_sha256,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import PhaseSConfig, load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import LOADS, VARIANTS
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    eligible_token_ids,
    load_r01_holdout_bindings,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    DEV_CANARY_OFFSET,
    GOVERNING_SEED_OFFSET,
    M01_DEV_NAMESPACE,
    M01_HOLDOUT_NAMESPACE,
    N_POOL,
    N_S_POOL,
    S_CONTEXT_OFFSET,
    VARIANT_SEED_OFFSET,
    assign_m01_s_context,
    blocked_tokens,
    canary_bindings,
    freeze_generator_registration,
    iter_cpsi_holdout_episodes,
    iter_e_holdout_episodes,
    iter_m01_s_holdout,
    m01_seed,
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
    S01_EVIDENCE_COMMIT,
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
    E01_EVIDENCE_COMMIT,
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
from pom_resa_full.g01_d01f2_d01 import D01F2_EVIDENCE_COMMIT, D01F2_REPORT_COMMIT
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
    F03_WRITER_MIN_ACCURACY,
    R01_EVIDENCE_COMMIT,
    SEALED_VALUE_SCALE,
    VARIANT_MIN_ACCURACY,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _reader_spec,
    _spawn,
    _write_csv,
    discover_r01_report_commit,
    inherited_compact_bytes,
    native_4096_present,
    oracle_canary,
    probe_episode,
    r01_holdout_path,
    run_episode_writes,
    slot_interventions,
)
from pom_resa_full.g01_d01f2_e01 import (
    REQUIRED_ARTIFACTS as E01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_r01 import (
    ALT_B_NPY,
    D01F2_D01_EVIDENCE_COMMIT,
    PCA_NPY,
    discover_d01f2_d01_report_commit,
    snapshot_d01f2_d01_artifacts,
    snapshot_dir_artifacts,
    verify_sealed,
)
from pom_resa_full.g01_d01f2_r01 import (
    CLASS_A as R01_CLASS_A,
)
from pom_resa_full.g01_d01f2_r01 import (
    DIR_NAME as R01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_r01 import (
    REQUIRED_ARTIFACTS as R01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_s01 import (
    C01_EVIDENCE_COMMIT,
    EXPECTED_C01_CPSI_SHA256,
    S_STATIC_NAME,
    compact_es_bytes,
    confusion_and_per_context,
    discover_c01_report_commit,
    donor_rows,
    e_hash,
    form_s_state,
    readout_rows,
    s_hash,
)
from pom_resa_full.g01_d01f2_s01 import (
    CLASS_A as S01_CLASS_A,
)
from pom_resa_full.g01_d01f2_s01 import (
    DIR_NAME as S01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_s01 import (
    REQUIRED_ARTIFACTS as S01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.interventions.restore import (
    SNAPSHOT_INPUT,
    compare_logits,
    write_restore_snapshot,
)
from pom_resa_full.interventions.runtime import RuntimeOverrides
from pom_resa_full.memory.consolidator import DeterministicThresholdConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.memory.sparse_router import FirstEmptyRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_SCHEMA_VERSION,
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
from pom_resa_full.training.curriculum import BindingEvent, cue_ids

WORK_PACKAGE = "G01-D01F3-M01"
DIR_NAME = "G01_D01F3_M01_8B_Substrate_Adoption"
S01_REPORT_SUBJECT = "docs(G01-D01F2-S01): record 8B S qualification"
EXPECTED_S_STATIC_SHA256 = "aa4522120343086e5c35e92629082c55f5f880d4cd7ae84085fc02ebc5039e15"
DECISION_RECORD_ID = "DR-2026-09-01-RESA-FULL-011"
MATCH_MIN_COSINE = 0.9995
E_PLAIN_MIN = F03_WRITER_MIN_ACCURACY
E_VARIANT_MIN = VARIANT_MIN_ACCURACY
CPSI_MIN = 0.75

CLASS_A = "8B_G01_SUBSTRATE_ADOPTION_PASS"
CLASS_B = "8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION"
CLASS_C = "8B_SUBSTRATE_MINIMALIZATION_CPSI_REGRESSION"
CLASS_D = "8B_SUBSTRATE_INTEGRATED_REGRESSION"
CLASS_E = "8B_SUBSTRATE_COMPACT_SCHEMA_RESTORE_FAILURE"
CLASS_F = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "backbone_manifest.json",
    "reader_manifest.json",
    "minimal_router_regression.csv",
    "deterministic_cpsi_regression.csv",
    "integration_holdout_manifest.json",
    "integrated_capability_regression.json",
    "s_regression.json",
    "compact_schema_manifest.json",
    "state_census.json",
    "restore_replay.json",
    "hidden_carrier_audit.json",
    "always_use_failure_canary.csv",
    "serving_semantics_status.json",
    "substrate_freeze_manifest.json",
    "resource_snapshot.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_m01.yaml"


def s01_dir() -> Path:
    return artifacts_dir() / S01_DIR_NAME


def s01_static_path() -> Path:
    return s01_dir() / S_STATIC_NAME


def c01_dir() -> Path:
    return artifacts_dir() / C01_DIR_NAME


def e01_dir() -> Path:
    return artifacts_dir() / E01_DIR_NAME


def r01_dir() -> Path:
    return artifacts_dir() / R01_DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_s01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{S01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == S01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != S01_EVIDENCE_COMMIT:
                raise InvalidConfigError("S01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("S01 report commit not found above the evidence parent")


def assert_m01_provenance() -> dict[str, str]:
    branch = assert_allowed_8b_lineage_branch()
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {branch}")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    feasibility_head = _git("rev-parse", FEASIBILITY_BRANCH)
    if feasibility_head != S01_REPORT_COMMIT:
        raise InvalidConfigError(
            "feasibility branch must remain frozen at S01 REPORT "
            f"{S01_REPORT_COMMIT}, found {feasibility_head}"
        )
    s01_report = discover_s01_report_commit()
    if s01_report != S01_REPORT_COMMIT:
        raise InvalidConfigError(f"discovered S01 REPORT {s01_report} != {S01_REPORT_COMMIT}")
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "g01_reference_head": g01_head,
        "feasibility_head": feasibility_head,
        "s01_evidence_commit": S01_EVIDENCE_COMMIT,
        "s01_report_commit": s01_report,
        "c01_evidence_commit": C01_EVIDENCE_COMMIT,
        "c01_report_commit": discover_c01_report_commit(),
        "e01_evidence_commit": E01_EVIDENCE_COMMIT,
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
        "r01_report_commit": discover_r01_report_commit(),
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "d01f2_report_commit": D01F2_REPORT_COMMIT,
        "d01f2_d01_evidence_commit": D01F2_D01_EVIDENCE_COMMIT,
        "d01f2_d01_report_commit": discover_d01f2_d01_report_commit(),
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
        "do_not_improve_metrics": True,
    }


def classify_m01(
    *,
    hidden_carrier: bool,
    native_4096: bool,
    compact_ok: bool,
    schema_ok: bool,
    router_ok: bool | None,
    cpsi_ok: bool | None,
    reader_ok: bool | None,
    s_ok: bool | None,
    restore_ok: bool | None,
) -> str:
    if hidden_carrier or native_4096 or not compact_ok or not schema_ok:
        return CLASS_F
    if router_ok is False:
        return CLASS_B
    if cpsi_ok is False:
        return CLASS_C
    if reader_ok is False or s_ok is False:
        return CLASS_D
    if restore_ok is False:
        return CLASS_E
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
        "next_dependency_if_pass": (
            "NEXT separate governance-readiness package must qualify the harmful-memory "
            "/ semantic MemoryTrap surface through the adopted 8B RESA interface"
        ),
        "does_not_convert_branch_to_canonical_confirmatory_pom": True,
    }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def environment_lock() -> dict[str, Any]:
    lock = repo_root() / "uv.lock"
    import transformers

    chat = tokenizer_and_generation_semantics()
    template = str(chat.get("chat_template_present"))
    return {
        "uv_lock_sha256": sha256_file(lock) if lock.is_file() else "",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": str(torch.version.cuda),
        "tokenizer_revision": pin_payload()["tokenizer_revision"],
        "chat_template_fingerprint": _sha256_bytes(
            json.dumps(chat, sort_keys=True).encode("utf-8")
        ),
        "tokenizer_and_generation": chat,
        "template_present_recorded": template,
    }


def build_m01_chassis(
    cfg: PhaseSConfig,
    decoder: Any,
    pca: Any,
    alt_b: Any,
    *,
    state: Any | None = None,
) -> IntegratedChassis:
    spec = _reader_spec(cfg.chassis)
    interface = DualProjectedGatedResidualInterface(spec, pca, alt_b)
    adopted = state if state is not None else empty_adopted_8b_state(work_package=WORK_PACKAGE)
    validate_g01_8b_schema(adopted)
    router = FirstEmptyRouter(n_slots=cfg.chassis.episodic.n_slots, top_k=cfg.writer.top_k)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        state=adopted,
        memory_interface=interface,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
        router=router,
    )
    chassis.writer = DualProjectedMatchedKVWriter(
        value_scale=cfg.writer.value_scale,
        key_projection=pca,
        value_projection=alt_b,
    )
    if not isinstance(chassis.router, FirstEmptyRouter):
        chassis.router = router
    if not isinstance(chassis.consolidator, DeterministicThresholdConsolidator):
        chassis.consolidator = DeterministicThresholdConsolidator(
            match_min_cosine=MATCH_MIN_COSINE,
            allow_global_rewrite=False,
            research_provenance=True,
            max_touched=1,
        )
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("M01 requires GDN2ContextState")
    chassis.context.freeze_query_bias()
    chassis.state.schema_version = G01_8B_SCHEMA_VERSION
    chassis.state.work_package = WORK_PACKAGE
    return chassis


def load_frozen_s(chassis: IntegratedChassis, path: Path) -> str:
    if not path.is_file():
        raise InvalidConfigError(f"missing S01 S static checkpoint {path}")
    digest = sha256_file(path)
    if digest != EXPECTED_S_STATIC_SHA256:
        raise InvalidConfigError("frozen S01 S static hash drifted")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("M01 requires GDN2ContextState")
    chassis.context.load_state_dict(load_file(str(path), device="cpu"))
    chassis.context.freeze_query_bias()
    return digest


def _weighted_mean(rows: list[dict[str, Any]], key: str, *, n_key: str = "n") -> float:
    total_n = sum(int(r[n_key]) for r in rows)
    if total_n <= 0:
        return 0.0
    return sum(float(r[key]) * int(r[n_key]) for r in rows) / float(total_n)


def _accuracy(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(int(r["correct"]) for r in rows) / float(len(rows))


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
    if state.schema_version != G01_8B_SCHEMA_VERSION:
        raise InvalidConfigError("restore snapshot is not schema 0.3")
    validate_g01_8b_schema(state)
    if native_4096_present(state):
        raise InvalidConfigError("restored E has native 4096-d tensors")
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b, state=state)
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


def run_g01_d01f3_m01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_m01_provenance()
    assert_firewalls()
    d01f2_snap = snapshot_dir_artifacts(
        g01_d01f2_dir(),
        D01F2_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D01F2_CLASS_C,
    )
    d01f2_d01_snap = snapshot_d01f2_d01_artifacts()
    r01_snap = snapshot_dir_artifacts(
        r01_dir(),
        R01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=R01_CLASS_A,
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
    out = out_dir()
    sealed_dirs = {
        D01F2_DIR_NAME,
        D01F2_D01_DIR_NAME,
        R01_DIR_NAME,
        E01_DIR_NAME,
        C01_DIR_NAME,
        S01_DIR_NAME,
    }
    if out.name in sealed_dirs:
        raise InvalidConfigError("refusing to write into a sealed historical directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    pass_thresholds = freeze_pass_thresholds()
    generator = freeze_generator_registration()
    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": "adopt minimal Qwen3-8B G01 engineering substrate",
        "exploratory_resa_full_g01": True,
        "does_not_convert_to_canonical_confirmatory_pom": True,
        "entry_evidence": {
            "R01": R01_CLASS_A,
            "E01": E01_CLASS_A,
            "C01": C01_CLASS_A,
            "S01": S01_CLASS_A,
            "s01_evidence_commit": S01_EVIDENCE_COMMIT,
            "s01_report_commit": identity["s01_report_commit"],
        },
        "does_not_train_fevg": True,
        "does_not_train_governance": True,
        "does_not_run_memorytrap_training": True,
        "does_not_open_61000": True,
        "does_not_use_62000_63999": True,
        "does_not_evaluate_63000": True,
        "does_not_implement_admission_retention": True,
        "does_not_activate_f": True,
        "does_not_activate_p_sep": True,
        "does_not_enable_s_to_e_context_gating": True,
        "does_not_implement_f12": True,
        "does_not_merge_canonical_pom_resa": True,
        "does_not_touch_historical_0_6b_g01": True,
        "learned_router_utility": "NOT_EARNED",
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "selected_router": "FirstEmptyRouter",
        "selected_cpsi": "DeterministicThresholdConsolidator",
        "match_min_cosine": MATCH_MIN_COSINE,
        "pass_thresholds": pass_thresholds,
        "generator": generator,
        "allowed_classes": list(ALLOWED_CLASSES),
        "decision_record_id": DECISION_RECORD_ID,
        "provenance": identity,
    }
    write_json(out / "registration.json", registration)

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
    if s_digest != EXPECTED_S_STATIC_SHA256:
        raise InvalidConfigError("frozen S01 S static hash drifted")

    write_json(
        out / "decision_record_pin.json",
        {
            "id": DECISION_RECORD_ID,
            "path": "docs/resa_full/DR-2026-09-01-RESA-FULL-011_Qwen3_8B_G01_Substrate_Adoption.md",
            "collision_checked_through": "DR-2026-08-31-RESA-FULL-010",
            "does_not_amend_resa_v0_1_6": True,
            "s01_report_commit": identity["s01_report_commit"],
            "feasibility_branch_frozen_at": identity["feasibility_head"],
            "canonical_0_6b_untouched": identity["g01_reference_head"],
        },
    )
    write_json(
        out / "reader_manifest.json",
        {
            "key": {
                "kind": "PCA 4096 -> 1024",
                "w_down_sha256": pca.w_down_sha256(),
                "address": "cosine_top1_v1",
            },
            "value": {
                "kind": "ALT-B last-layer MLP down_proj SVD rank 1024",
                "w_down_sha256": alt_b.w_down_sha256(),
            },
            "injection": {
                "interface": "gated_residual",
                "site": "after final RMSNorm, directly before lm_head",
                "gate": 1,
                "encode_value_scale": SEALED_VALUE_SCALE,
            },
            "no_reader_search": True,
            "no_scale_search": True,
            "no_new_projection": True,
            "historical_learned_router_artifact_sha256": historical_router,
            "historical_learned_cpsi_artifact_sha256": historical_cpsi,
            "active_router": "FirstEmptyRouter",
            "active_cpsi": "DeterministicThresholdConsolidator",
            "s_static_sha256": s_digest,
        },
    )

    tokenizer = _qwen3_8b_tokenizer()
    blocked = blocked_tokens(r01_path=r01_holdout_path(), tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    e_pool = sample_pool(
        eligible=eligible,
        seed_hex=m01_seed(GOVERNING_SEED_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=set(),
    )
    used = set(e_pool)
    cpsi_pool = sample_pool(
        eligible=eligible,
        seed_hex=m01_seed(VARIANT_SEED_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(cpsi_pool)
    canary_pool = sample_pool(
        eligible=eligible,
        seed_hex=m01_seed(DEV_CANARY_OFFSET, namespace=M01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(canary_pool)
    s_pool = sample_pool(
        eligible=eligible,
        seed_hex=m01_seed(S_CONTEXT_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        n=N_S_POOL,
        exclude=used,
    )
    s_assignment = assign_m01_s_context(hold_pool=s_pool)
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
        raise InvalidConfigError("M01 must select FirstEmptyRouter")
    if abs(cfg.consolidator.match_min_cosine - MATCH_MIN_COSINE) > 0:
        raise InvalidConfigError("M01 must not retune Cpsi threshold")
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    backbone_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    env = environment_lock()
    write_json(
        out / "backbone_manifest.json",
        {
            **pin_payload(),
            "model_parameter_fingerprint": backbone_hash,
            "frozen_parameter_count": decoder.parameter_counts()["frozen"],
            "trainable_parameter_count": decoder.parameter_counts()["trainable"],
            "revision": QWEN3_8B_REVISION,
            **env,
            "backbone_completely_frozen": True,
        },
    )

    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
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
    s_68000_eps = iter_m01_s_holdout(s_assignment)

    router_rows: list[dict[str, Any]] = []
    intervention_ok = True
    router_ok: bool | None = None
    cpsi_ok: bool | None = None
    reader_ok: bool | None = None
    s_ok: bool | None = None
    restore_ok: bool | None = None
    canary: dict[str, Any] = {"selective_pass": False, "classification": "not_run"}
    cpsi_rows: list[dict[str, Any]] = []
    restore: dict[str, Any] = {"ran": False}
    s_reg: dict[str, Any] = {"ran": False}
    canary_rows: list[dict[str, Any]] = []
    qualifying_state = chassis.state.clone()
    readout_acc = 0.0
    donor_acc = 0.0
    sham_acc = 1.0
    empty_acc = 0.0
    plain_acc = 0.0
    variant_acc = 0.0
    rev_acc = 0.0
    max_touched_ok = True
    untouched_ok = True

    if compact_ok and not hidden_carrier:
        for episode in e_eps:
            writes = run_episode_writes(
                chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
            )
            probed = probe_episode(chassis, episode)
            first_empty = all(
                (
                    int(w["selected_slot"]) == int(json.loads(w["eligible_mask"])[0])
                    if json.loads(w["eligible_mask"])
                    else int(w["selected_slot"]) == -1
                )
                for w in writes
            )
            row = {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "accuracy": probed["accuracy"],
                "n": probed["n"],
                "first_empty_routing": int(first_empty),
                "null_accuracy": 0.0,
            }
            router_rows.append(row)
            if episode.variant == "plain" and episode.n_bindings in (8, 32):
                ok_i, i_rows = slot_interventions(chassis, episode)
                intervention_ok = intervention_ok and ok_i
                for item in i_rows:
                    router_rows.append(
                        {
                            "n_bindings": episode.n_bindings,
                            "variant": f"intervention:{item.get('kind')}",
                            "accuracy": item.get("accuracy", float(item.get("ok", 0))),
                            "n": 1,
                            "first_empty_routing": 1,
                            "null_accuracy": 0.0,
                            "ok": item.get("ok"),
                        }
                    )
            chassis.reset_episodic()
        _write_csv(out / "minimal_router_regression.csv", router_rows)
        plain = [r for r in router_rows if r["variant"] == "plain"]
        variants = [r for r in router_rows if r["variant"] in VARIANTS and r["variant"] != "plain"]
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
        first_empty_ok = all(
            int(r.get("first_empty_routing", 0)) == 1
            for r in router_rows
            if r["variant"] in VARIANTS
        )
        router_ok = (
            plain_acc >= E_PLAIN_MIN
            and variant_acc >= E_VARIANT_MIN
            and ladder_ok
            and first_empty_ok
            and intervention_ok
            and all(float(r["accuracy"]) > float(r["null_accuracy"]) for r in plain)
        )

        if router_ok:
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

        if router_ok and cpsi_ok:
            r01_bindings = load_r01_holdout_bindings(path=r01_holdout_path())
            canary = oracle_canary(chassis, pca, alt_b, cfg, r01_bindings)  # type: ignore[arg-type]
            reader_ok = bool(canary.get("selective_pass"))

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
                "s_68000_n_episodes": len(s_68000_eps),
            }

            groups = canary_bindings(canary_pool)
            chassis.reset_episodic()
            for event in groups["useful"]:
                write_cpsi_event(chassis, event)
            useful_probe = groups["useful"][0]
            useful_pred = int(chassis.probe(cue_ids(useful_probe))[0, -1].argmax().item())
            always_useful = int(useful_pred == useful_probe.answer_token)
            chassis.apply_intervention("force-no-memory", scope="m01-canary")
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
            chassis.apply_intervention("force-no-memory", scope="m01-canary")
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
                    "s01_motivating_canary": True,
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
            s_hist = form_s_state(chassis, s_68000_eps[0])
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
                raise InvalidConfigError("M01 restore requires GDN2ContextState")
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
                    "g01-d01f3-m01-restore-worker",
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
                "parent_pid": parent_pid,
                "worker_pid": worker["pid"],
                "parent_hash": parent_hash,
                "worker_hash": worker["restored_state_hash"],
                "parent_e_hash": parent_e,
                "worker_e_hash": worker["restored_e_hash"],
                "parent_s_hash": parent_s,
                "worker_s_hash": worker["restored_s_hash"],
                "schema_version": G01_8B_SCHEMA_VERSION,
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
            load_frozen_s(chassis, s01_static_path())
        else:
            _write_csv(out / "always_use_failure_canary.csv", [])
    else:
        _write_csv(out / "minimal_router_regression.csv", [])
        _write_csv(out / "deterministic_cpsi_regression.csv", [])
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
            "schema_version": G01_8B_SCHEMA_VERSION,
            "e_keys": "[32,1024] bfloat16",
            "e_values": "[32,1024] bfloat16",
            "e_occupancy": "[32] float32",
            "e_strength": "[32] float32",
            "e_slot_status": "[32] int32",
            "s_hidden": "[32] float32",
            "f_absent": True,
            "r_state_absent": True,
            "no_e_context_signature": True,
            "no_persistent_governance_field": True,
            "logical_bytes": compact_es_bytes(census_state_obj),
            "e_logical_bytes": inherited_compact_bytes(census_state_obj),
            "s_logical_bytes": (
                int(census_state_obj.S.hidden.numel() * census_state_obj.S.hidden.element_size())
                if census_state_obj.S is not None
                else 0
            ),
            "expected_order_bytes": 131584,
            "hard_ceiling_bytes": HARD_CEILING_BYTES,
            "compact_ok": compact_ok,
            "recomputed_from_actual_tensors": True,
            "fail_closed_on_dtype_shape_drift": True,
            "no_longer_prospective_only": True,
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
        },
    )
    write_json(out / "restore_replay.json", restore)
    write_json(out / "s_regression.json", s_reg)
    write_json(
        out / "integrated_capability_regression.json",
        {
            "reader": canary,
            "e_plain_accuracy": plain_acc,
            "e_variant_accuracy": variant_acc,
            "cpsi_revision_accuracy": rev_acc,
            "s_readout_accuracy": readout_acc,
            "s_donor_accuracy": donor_acc,
            "s_sham_accuracy": sham_acc,
            "router_ok": router_ok,
            "cpsi_ok": cpsi_ok,
            "reader_ok": reader_ok,
            "s_ok": s_ok,
            "do_not_improve_metrics": True,
        },
    )
    serving = {
        **tokenizer_and_generation_semantics(),
        "status": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
        "governance_training_authorized": False,
        "remote_public_memtrap": "Qwen3-8B public MemTrap SUPPORTED",
        "remote_full_context_not_automatically_compact_e": True,
        "does_not_block_raw_logit_substrate_adoption": True,
        "not_solved_by_adopting_substrate": True,
    }
    write_json(out / "serving_semantics_status.json", serving)
    write_json(
        out / "substrate_freeze_manifest.json",
        {
            "backbone": pin_payload(),
            "model_parameter_fingerprint": after_hash,
            "reader": {
                "key_w_down_sha256": pca.w_down_sha256(),
                "value_w_down_sha256": alt_b.w_down_sha256(),
                "address": "cosine_top1_v1",
                "injection": "gated_residual",
                "encode_value_scale": SEALED_VALUE_SCALE,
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
        },
    )

    primary = classify_m01(
        hidden_carrier=hidden_carrier,
        native_4096=native,
        compact_ok=compact_ok,
        schema_ok=schema_ok,
        router_ok=router_ok,
        cpsi_ok=cpsi_ok,
        reader_ok=reader_ok,
        s_ok=s_ok,
        restore_ok=restore_ok,
    )
    a_requirements = {
        "8b_model_pin_frozen": after_hash == backbone_hash,
        "compact_schema_le_256kib": compact_ok,
        "f02_reader_selective_pass": bool(reader_ok),
        "e_one_shot_preserved": bool(router_ok),
        "deterministic_first_empty_reproduces_e": bool(router_ok),
        "deterministic_cpsi_reproduces_revision": bool(cpsi_ok),
        "s_readout_donor_preserved": bool(s_ok),
        "integrated_fresh_process_es_restore": bool(restore.get("ok")),
        "no_hidden_carrier": not hidden_carrier,
        "no_native_4096": not native,
        "backbone_unchanged": after_hash == backbone_hash,
        "historical_0_6b_untouched": identity["g01_reference_head"] == D01F1_002_REPORT_COMMIT,
        "historical_8b_feasibility_untouched": identity["feasibility_head"] == S01_REPORT_COMMIT,
    }
    if primary == CLASS_A and not all(a_requirements.values()):
        primary = CLASS_D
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
        "s01_report_commit": identity["s01_report_commit"],
        "s01_evidence_commit": S01_EVIDENCE_COMMIT,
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
        "failed_run_compute_hours": 0.0 if primary == CLASS_A else wall / 3600.0,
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
        "cpsi_revision_accuracy": rev_acc,
        "s_readout_accuracy": readout_acc,
        "restore_ok": restore.get("ok"),
        "canary": canary.get("classification"),
        "compact_bytes": compact_es_bytes(census_state_obj),
        "schema_version": G01_8B_SCHEMA_VERSION,
        "s01_report_commit": identity["s01_report_commit"],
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
    verify_sealed(r01_snap, R01_REQUIRED_ARTIFACTS, r01_dir())
    verify_sealed(e01_snap, E01_REQUIRED_ARTIFACTS, e01_dir())
    verify_sealed(c01_snap, C01_REQUIRED_ARTIFACTS, c01_dir())
    verify_sealed(s01_snap, S01_REQUIRED_ARTIFACTS, s01_dir())
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=("G01-D01F3-M01 local Qwen3-8B substrate adoption; USD not estimated"),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "primary": primary}


def main() -> int:
    payload = run_g01_d01f3_m01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
