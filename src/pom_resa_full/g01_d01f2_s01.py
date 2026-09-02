"""G01-D01F2-S01: Qwen3-8B compact S context/access-state portability.

Ports historical F05 compact GDN2-style S onto the frozen R01/E01/C01 8B
substrate. Does not train FEVG/governance, enable an S->E context gate,
migrate canonical RESA, activate F/learned F07/P_sep, install schema 0.3,
open 61000, use 62000-63999, freeze a release candidate, implement F12,
or run MemoryTrap training.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from pom_resa_full.backbone.projected_reader import DualProjectedMatchedKVWriter
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b, pin_payload
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    CANONICAL_N_SLOTS,
    CANONICAL_S_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
    tensor_sha256,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import PhaseSConfig, load_g01_d01f2_s01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.s_qualification import (
    deployed_readout_row,
    effective_rank,
    flattened_probe_accuracy,
    geometry_warning,
    pairwise_cosines,
    sham_state,
    within_between_distance,
)
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    BASIC_E_LOADS,
    C01_DEV_NAMESPACE,
    C01_HOLDOUT_NAMESPACE,
    c01_seed,
    iter_holdout_revision_episodes,
    make_pool_bindings,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    GEOMETRY_DEV_OFFSET as C01_GEOM,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    GOVERNING_SEED_OFFSET as C01_GOV,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    N_POOL as C01_N_POOL,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    TRAINING_DEV_OFFSET as C01_TRAIN,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    sample_pool as c01_sample_pool,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    iter_holdout_episodes as e01_iter_holdout,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    eligible_token_ids,
    load_r01_holdout_bindings,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    GEOMETRY_DEV_OFFSET,
    GOVERNING_SEED_OFFSET,
    N_POOL,
    S01_DEV_NAMESPACE,
    S01_HOLDOUT_NAMESPACE,
    TRAINING_DEV_OFFSET,
    assign_context_tokens,
    blocked_tokens,
    freeze_generator_registration,
    iter_s01_dev_episodes,
    iter_s01_holdout_episodes,
    s01_seed,
    sample_pool,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    CLASS_C as D01F2_CLASS_C,
)
from pom_resa_full.g01_d01f2 import (
    D01F1_002_REPORT_COMMIT,
    USER_OBSERVED_CUMULATIVE_USD,
    assert_allowed_8b_lineage_branch,
    g01_d01f2_dir,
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
    E01_SIMILAR_KEY_N8_FLOOR,
    EXPECTED_E01_ROUTER_SHA256,
    SIMILAR_KEY_N8_MIN,
    discover_e01_report_commit,
    load_frozen_e01_router,
    rebuild_e01_holdout_pool,
    run_cpsi_episode,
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
    R01_EVIDENCE_COMMIT,
    SEALED_VALUE_SCALE,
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
from pom_resa_full.interventions.restore import compare_logits, write_restore_snapshot
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GatedDeltaNet2, GDN2ContextState
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state, logical_bytes
from pom_resa_full.state.hashing import domain_hash, hash_state, hash_tensor, hash_tensor_map
from pom_resa_full.state.schema import (
    ALLOWED_S_TENSORS,
    G01_8B_SCHEMA_VERSION,
    ContextState,
    IntegratedMemoryState,
    replace_component,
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
from pom_resa_full.training.curriculum import BindingEvent, ContextSchemaEpisode, context_ids
from pom_resa_full.training.tbptt import build_tbptt

WORK_PACKAGE = "G01-D01F2-S01"
DIR_NAME = "G01_D01F2_S01_8B_S"
C01_EVIDENCE_COMMIT = "999d99c495366d49bda96d391e70f7b5995b5d29"
C01_REPORT_SUBJECT = "docs(G01-D01F2-C01): record 8B Cpsi qualification"
EXPECTED_C01_CPSI_SHA256 = "a2018bc51d8ade132b37511be89125d2d9c9c8a5347e7596a9a7c3d9259defec"
S_STATIC_NAME = "s_static.safetensors"
S_HIDDEN_DIM = 32
S_LOGICAL_BYTES = 128
CAPABILITY_LABEL = "contextual_state_discrimination_and_donor_sensitive_causal_use"

CLASS_A = "8B_S_CONTEXT_ACCESS_PORTABILITY_PASS"
CLASS_B = "8B_SQUAL_READOUT_FAIL"
CLASS_C = "8B_SQUAL_CAUSAL_DONOR_FAIL"
CLASS_D = "8B_S_BASIC_E_REGRESSION"
CLASS_E = "8B_S_COMPACT_RESTORE_FAILURE"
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
    "c01_pin.json",
    "s_training_manifest.json",
    "s_state_contract.json",
    "s_geometry.json",
    "s_readout.csv",
    "s_donor_swap.csv",
    "empty_e_independence.csv",
    "e_cpsi_regression.csv",
    "s_off_comparator.json",
    "compact_boundary_audit.json",
    "restore_replay.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "oracle_reader_regression.json",
    "resource_snapshot.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_s01.yaml"


def c01_dir() -> Path:
    return artifacts_dir() / C01_DIR_NAME


def c01_cpsi_path() -> Path:
    return c01_dir() / "cpsi_static.pt"


def e01_dir() -> Path:
    return artifacts_dir() / E01_DIR_NAME


def e01_router_path() -> Path:
    return e01_dir() / "router_static.pt"


def r01_dir() -> Path:
    return artifacts_dir() / R01_DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_c01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{C01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == C01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != C01_EVIDENCE_COMMIT:
                raise InvalidConfigError("C01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("C01 report commit not found above the evidence parent")


def assert_s01_provenance() -> dict[str, str]:
    branch = assert_allowed_8b_lineage_branch()
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    c01_report = discover_c01_report_commit()
    e01_report = discover_e01_report_commit()
    r01_report = discover_r01_report_commit()
    d01f2_d01_report = discover_d01f2_d01_report_commit()
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "g01_reference_head": g01_head,
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "d01f2_report_commit": D01F2_REPORT_COMMIT,
        "d01f2_d01_evidence_commit": D01F2_D01_EVIDENCE_COMMIT,
        "d01f2_d01_report_commit": d01f2_d01_report,
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
        "r01_report_commit": r01_report,
        "e01_evidence_commit": E01_EVIDENCE_COMMIT,
        "e01_report_commit": e01_report,
        "c01_evidence_commit": C01_EVIDENCE_COMMIT,
        "c01_report_commit": c01_report,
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


def freeze_training_policy() -> dict[str, Any]:
    tbptt = build_tbptt()
    return {
        "frozen_before_inspection": True,
        "optimizer": "Adam",
        "lr": 0.003,
        "s_lr": 0.003,
        "historical_s_lr": 0.003,
        "scheduler": "none",
        "n_epochs": 20,
        "historical_n_epochs": 20,
        "max_steps": "n_epochs * registered_dev_episodes",
        "batch": 1,
        "microbatch": 1,
        "training_seed": 0,
        "checkpoint_selection_rule": "last_registered_training_step",
        "early_stop_rule": "none",
        "tbptt_horizon": tbptt.horizon,
        "historical_tbptt_horizon": 1,
        "detach_sites": list(tbptt.detach_sites),
        "initialization": {
            "erase_init_bias": 2.0,
            "write_init_bias": 1.0,
            "query_bias": "zeros_frozen",
            "context_gate_scale": 0.0,
        },
        "readout_architecture": "SReadout rho Linear(32,32)+tanh then cls Linear(32,2)",
        "phi": "frozen_qwen3_8b_input_embeddings",
        "historical_successful_phi": "frozen_input_embeddings",
        "historical_failed_phi": "qwen_last_hidden",
        "broad_phi_search_repeated": False,
        "trainable": "GDN2 static parameters + deployed S readout only",
        "frozen": [
            "backbone",
            "reader",
            "key_pca",
            "alt_b",
            "e_writer",
            "router",
            "cpsi",
            "W_q",
            "context_gate_scale",
        ],
        "e_cpsi_must_not_coadapt": True,
        "learned_router_utility_earned": False,
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "eight_b_deviations": [
            "GDN2 input_dim is 4096 (Qwen3-8B embed width) vs historical 1024",
            "static 4096->32 maps are parameters, not S.hidden trajectory state",
            "inherited compact E is BF16 1024-d from C01, not F05 float32 1024-d",
            "context tokens sampled in 67000-band; historical F05 IDs not copied",
            "Cpsi loaded from exact C01 checkpoint, not F04 0.6B weights",
            (
                "freeze_E_writes remains true in YAML; runtime unfreeze is only "
                "for E/Cpsi regression and restore writes"
            ),
        ],
    }


def freeze_pass_thresholds() -> dict[str, Any]:
    return {
        "frozen_before_holdout_inspection": True,
        "squal_readout_min_accuracy": 0.875,
        "squal_donor_min_accuracy": 0.875,
        "squal_sham_max_accuracy": 0.625,
        "historical_readout": 1.0,
        "historical_donor": 1.0,
        "historical_sham": 0.444,
        "s_geometry_max_mean_cosine": 0.99,
        "s_geometry_min_effective_rank": 1.5,
        "geometry_warning_is_not_failure": True,
        "low_effective_rank_is_not_failure": True,
        "do_not_enlarge_s_for_geometry": True,
        "basic_e_regression_min_accuracy": BASIC_E_MIN,
        "similar_key_n8_prior_floor": E01_SIMILAR_KEY_N8_FLOOR,
        "similar_key_n8_min_accuracy": SIMILAR_KEY_N8_MIN,
        "s_active_vs_zero_max_drop": 0.05,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "s_hidden_dim": S_HIDDEN_DIM,
        "s_dtype": "float32",
        "s_logical_bytes": S_LOGICAL_BYTES,
    }


def classify_s01(
    *,
    hidden_carrier: bool,
    native_4096: bool,
    compact_ok: bool,
    s_contract_ok: bool,
    readout_ok: bool | None,
    donor_ok: bool | None,
    empty_e_ok: bool | None,
    basic_e_ok: bool | None,
    restore_ok: bool | None,
) -> str:
    if hidden_carrier or native_4096 or not compact_ok or not s_contract_ok:
        return CLASS_F
    if readout_ok is False:
        return CLASS_B
    if donor_ok is False or empty_e_ok is False:
        return CLASS_C
    if basic_e_ok is False:
        return CLASS_D
    if restore_ok is False:
        return CLASS_E
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    return {
        "primary": primary,
        "authorizes_governance_fevg_training": False,
        "authorizes_s_to_e_context_gate": False,
        "authorizes_canonical_migration": False,
        "authorizes_schema_0_3": False,
        "authorizes_f12": False,
        "authorizes_memorytrap_training": False,
        "authorizes_learned_f07": False,
        "authorizes_p_sep": False,
        "capability_if_pass": CAPABILITY_LABEL if primary == CLASS_A else None,
        "does_not_establish": [
            "S-conditioned E addressing",
            "learned context-gate utility",
            "semantic world-state representation",
            "rich high-dimensional context",
            "governance / NULL choice",
            "MemoryTrap suppression",
            "history-conditioned acquisition",
            "canonical 8B migration",
            "FEVG success",
            "F12 authorization",
        ],
        "next_dependency_if_pass": "STOP and return for external review; do not train governance",
        "return_for_external_review": primary == CLASS_A,
    }


def rebuild_c01_holdout_pool(tokenizer: Any) -> list[int]:
    from pom_resa_full.fixtures.g01_d01f2_c01_holdout import blocked_tokens as c01_blocked

    blocked = c01_blocked(r01_path=r01_holdout_path(), tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    geom_pool = c01_sample_pool(
        eligible=eligible,
        seed_hex=c01_seed(C01_GEOM, namespace=C01_DEV_NAMESPACE),
        n=C01_N_POOL,
        exclude=set(),
    )
    used = set(geom_pool)
    train_pool = c01_sample_pool(
        eligible=eligible,
        seed_hex=c01_seed(C01_TRAIN, namespace=C01_DEV_NAMESPACE),
        n=C01_N_POOL,
        exclude=used,
    )
    used |= set(train_pool)
    return c01_sample_pool(
        eligible=eligible,
        seed_hex=c01_seed(C01_GOV, namespace=C01_HOLDOUT_NAMESPACE),
        n=C01_N_POOL,
        exclude=used,
    )


@contextmanager
def allow_e_writes(chassis: IntegratedChassis) -> Iterator[None]:
    """Permit explicit E/Cpsi writes without co-adapting S training.

    YAML freeze_E_writes stays true so S training and empty-E formation cannot
    mutate E. TASK 10/11 require ordinary writes and Cpsi revision, so those
    sites temporarily override the flag. probe() remains read-only either way.
    """
    previous = chassis.runtime.freeze_E_writes
    chassis.runtime.freeze_E_writes = False
    try:
        yield
    finally:
        chassis.runtime.freeze_E_writes = previous


def compact_es_bytes(state: IntegratedMemoryState) -> int:
    total = inherited_compact_bytes(state)
    if state.S is not None:
        total += logical_bytes(state.S.hidden)
    return total


def e_hash(state: IntegratedMemoryState) -> str:
    """Hash of E only.

    Schema 0.3 forbids constructing an IntegratedMemoryState with S absent, so the
    historical replace_component(S=None) path is used only for schema 0.2.
    """
    if state.schema_version == G01_8B_SCHEMA_VERSION:
        if state.E is None:
            return domain_hash("absent.E", b"")
        field_hashes = hash_tensor_map(state.E.tensor_map())
        blob = json.dumps(field_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return domain_hash("class.E", blob)
    return hash_state(replace_component(state, S=None))


def s_hash(state: IntegratedMemoryState) -> str:
    if state.S is None:
        return ""
    return hash_tensor("S.hidden", state.S.hidden)


def build_s01_chassis(
    cfg: PhaseSConfig,
    decoder: Any,
    pca: Any,
    alt_b: Any,
    *,
    router: IndependentScoreTopKRouter | None = None,
    state: IntegratedMemoryState | None = None,
) -> IntegratedChassis:
    spec = _reader_spec(cfg.chassis)
    from pom_resa_full.backbone.projected_reader import DualProjectedGatedResidualInterface

    interface = DualProjectedGatedResidualInterface(spec, pca, alt_b)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        state=state,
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
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        chassis.router = IndependentScoreTopKRouter(
            hidden_dim=CANONICAL_E_DIM,
            n_slots=cfg.chassis.episodic.n_slots,
            top_k=cfg.writer.top_k,
        )
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("S01 requires GDN2ContextState")
    chassis.context.freeze_query_bias()
    return chassis


def load_frozen_c01_cpsi(chassis: IntegratedChassis, path: Path) -> str:
    if not path.is_file():
        raise InvalidConfigError(f"missing C01 Cpsi checkpoint {path}")
    digest = sha256_file(path)
    if digest != EXPECTED_C01_CPSI_SHA256:
        raise InvalidConfigError("frozen C01 Cpsi hash drifted")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("S01 requires LearnedBoundaryConsolidator")
    chassis.consolidator.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    chassis.freeze_cpsi()
    return digest


def _phi(chassis: IntegratedChassis, token: int) -> torch.Tensor:
    return chassis.decoder.embed(context_ids(token))


def form_s_tensor(chassis: IntegratedChassis, episode: ContextSchemaEpisode) -> torch.Tensor:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("S01 requires GDN2ContextState")
    chassis.reset_context()
    assert chassis.state.S is not None
    state = chassis.state.S.hidden
    for token in episode.context_tokens:
        state = chassis.context.recurrence(_phi(chassis, token), state)
    for token in episode.distractor_tokens:
        state = chassis.context.recurrence(_phi(chassis, token), state)
    return state


def form_s_state(chassis: IntegratedChassis, episode: ContextSchemaEpisode) -> ContextState:
    tensor = form_s_tensor(chassis, episode)
    return ContextState(hidden=tensor.detach().cpu().contiguous())


def audit_s_carrier(module: GDN2ContextState) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    extra_recurrent: list[str] = []
    for name, _param in module.delta.named_parameters():
        items.append(
            {
                "item": f"delta.{name}",
                "class": "static_trained_parameter",
                "trajectory_state": False,
            }
        )
    for name, _buf in module.delta.named_buffers():
        extra_recurrent.append(f"delta.buffer.{name}")
        items.append(
            {
                "item": f"delta.buffer.{name}",
                "class": "undeclared_recurrent_buffer",
                "trajectory_state": True,
            }
        )
    for name, _param in module.readout.named_parameters():
        items.append(
            {
                "item": f"readout.{name}",
                "class": "static_trained_parameter",
                "trajectory_state": False,
            }
        )
    for name, _param in module.W_q.named_parameters():
        items.append(
            {
                "item": f"W_q.{name}",
                "class": "static_trained_parameter",
                "trajectory_state": False,
                "notes": "frozen zeros; context gate OFF",
            }
        )
    items.append(
        {
            "item": "context_gate_scale",
            "class": "static_trained_parameter",
            "trajectory_state": False,
            "notes": "frozen zero; context gate OFF",
        }
    )
    items.append(
        {
            "item": "S.hidden",
            "class": "trajectory_state",
            "trajectory_state": True,
            "shape": [S_HIDDEN_DIM],
            "dtype": "float32",
            "logical_bytes": S_LOGICAL_BYTES,
        }
    )
    attrs = {
        "state_dim": module.state_dim,
        "input_dim": module.input_dim,
        "n_contexts": module.readout.n_contexts,
    }
    probe = GatedDeltaNet2(8, 4)
    contract_ok = (
        extra_recurrent == []
        and list(ALLOWED_S_TENSORS) == ["hidden"]
        and int(module.state_dim) == S_HIDDEN_DIM
        and list(probe.named_buffers()) == []
        and int(module.input_dim) == QWEN3_8B_HIDDEN
    )
    return {
        "allowed_s_tensors": list(ALLOWED_S_TENSORS),
        "s_hidden_dim": int(module.state_dim),
        "s_dtype": "float32",
        "s_logical_bytes": S_LOGICAL_BYTES,
        "phi_input_dim": int(module.input_dim),
        "static_adapter_4096_to_32": int(module.input_dim) == QWEN3_8B_HIDDEN,
        "adapter_does_not_enlarge_s": int(module.state_dim) == S_HIDDEN_DIM,
        "gdn2_named_buffers": [n for n, _ in module.delta.named_buffers()],
        "probe_gdn2_named_buffers": [n for n, _ in probe.named_buffers()],
        "python_runtime_attributes": attrs,
        "items": items,
        "extra_recurrent_variables": extra_recurrent,
        "no_hidden_recurrent_buffer": extra_recurrent == [],
        "no_e_context_signature": True,
        "schema_0_3_installed": False,
        "contract_ok": contract_ok,
    }


def train_s(
    chassis: IntegratedChassis,
    episodes: list[ContextSchemaEpisode],
    *,
    lr: float,
    n_epochs: int,
    seed: int,
) -> list[dict[str, Any]]:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("train_s requires GDN2ContextState")
    params = [p for p in chassis.context.operator_parameters() if p.requires_grad]
    if not params:
        raise InvalidConfigError("no trainable S operator parameters")
    optimizer = torch.optim.Adam(params, lr=lr)
    curves: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for epoch in range(n_epochs):
        correct = 0
        n = 0
        losses: list[float] = []
        perm = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed + epoch))
        for idx in perm.tolist():
            episode = episodes[int(idx)]
            chassis.reset_context()
            assert chassis.state.S is not None
            state = chassis.state.S.hidden
            for token in episode.context_tokens:
                state = chassis.context.recurrence(_phi(chassis, token), state)
            for token in episode.distractor_tokens:
                state = chassis.context.recurrence(_phi(chassis, token), state)
            logits = chassis.context.readout.logits(state)
            target = torch.tensor(episode.schema_id, device=logits.device, dtype=torch.long)
            loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            pred = int(logits.detach().argmax().item())
            correct += int(pred == episode.schema_id)
            n += 1
            losses.append(float(loss.detach().item()))
            chassis.state.S = ContextState(hidden=state.detach().cpu().contiguous())
            chassis.hard_boundary()
        curves.append(
            {
                "epoch": epoch,
                "accuracy": correct / float(n) if n else 0.0,
                "n": n,
                "loss": sum(losses) / float(len(losses)) if losses else 0.0,
            }
        )
    return curves


def s_geometry(
    chassis: IntegratedChassis,
    episodes: list[ContextSchemaEpisode],
    cfg: PhaseSConfig,
) -> dict[str, Any]:
    labeled: list[tuple[int, torch.Tensor]] = []
    distractor_cos: list[float] = []
    norms: list[float] = []
    for episode in episodes:
        formed = form_s_tensor(chassis, episode).detach().cpu()
        labeled.append((episode.schema_id, formed))
        norms.append(float(formed.float().norm().item()))
        if episode.variant == "plain":
            dists = [
                other
                for other in episodes
                if other.schema_id == episode.schema_id and other.variant == "distractor"
            ]
            if dists:
                post = form_s_tensor(chassis, dists[0]).detach().cpu()
                a = torch.nn.functional.normalize(formed.reshape(1, -1), dim=-1)
                b = torch.nn.functional.normalize(post.reshape(1, -1), dim=-1)
                distractor_cos.append(float((a * b).sum().item()))
    tensors = [t for _, t in labeled]
    pairwise = pairwise_cosines(tensors)
    rank = effective_rank(tensors)
    wb = within_between_distance(labeled)
    mean_cos = float(sum(pairwise) / len(pairwise)) if pairwise else 0.0
    warning = geometry_warning(
        mean_pairwise_cosine=mean_cos,
        rank=float(rank["effective_rank"]),
        thresholds=cfg.thresholds,
    )
    return {
        "n_states": len(tensors),
        "pairwise_cosine": pairwise,
        "mean_pairwise_cosine": mean_cos,
        "min_pairwise_cosine": min(pairwise) if pairwise else None,
        "max_pairwise_cosine": max(pairwise) if pairwise else None,
        "effective_rank": rank,
        "within_between": wb,
        "mean_distractor_cosine": (
            float(sum(distractor_cos) / len(distractor_cos)) if distractor_cos else None
        ),
        "s_norm_mean": float(sum(norms) / len(norms)) if norms else None,
        "s_norm_min": min(norms) if norms else None,
        "s_norm_max": max(norms) if norms else None,
        "s_geometry_warning": warning,
        "s_geometry_max_mean_cosine": cfg.thresholds.s_geometry_max_mean_cosine,
        "s_geometry_min_effective_rank": cfg.thresholds.s_geometry_min_effective_rank,
        "logical_s_bytes": S_LOGICAL_BYTES,
        "operator": "gdn2_vector",
        "conv_state_present": False,
        "geometry_is_descriptive": True,
        "low_rank_is_not_failure": True,
    }


def readout_rows(
    chassis: IntegratedChassis,
    episodes: list[ContextSchemaEpisode],
    *,
    condition: str,
    mutate: str = "formed",
) -> list[dict[str, Any]]:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("readout requires GDN2ContextState")
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        state = form_s_state(chassis, episode)
        if mutate == "zero":
            state = ContextState(hidden=torch.zeros_like(state.hidden))
        elif mutate == "random":
            g = torch.Generator().manual_seed(int(episode.seed) + 97)
            state = ContextState(hidden=torch.randn(state.hidden.shape, generator=g))
        elif mutate == "sham":
            state = sham_state(state, seed=int(episode.seed) + 13)
        row = deployed_readout_row(
            chassis.context,
            state,
            schema_id=episode.schema_id,
            seed=episode.seed,
            partition=episode.partition,
            variant=episode.variant,
        )
        row["condition"] = condition
        rows.append(row)
    return rows


def confusion_and_per_context(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        true = int(row["schema_id"])
        pred = int(row["predicted"])
        if true in (0, 1) and pred in (0, 1):
            matrix[true][pred] += 1
    per_context: dict[str, float] = {}
    for schema in (0, 1):
        subset = [r for r in rows if int(r["schema_id"]) == schema]
        n = len(subset)
        acc = sum(int(r["correct"]) for r in subset) / float(n) if n else 0.0
        per_context[str(schema)] = acc
    n = len(rows)
    acc = sum(int(r["correct"]) for r in rows) / float(n) if n else 0.0
    return {
        "confusion_matrix": matrix,
        "per_context_accuracy": per_context,
        "accuracy": acc,
        "n": n,
    }


def donor_rows(
    chassis: IntegratedChassis, holdout: list[ContextSchemaEpisode]
) -> list[dict[str, Any]]:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("donor swap requires GDN2ContextState")
    module = chassis.context
    by_schema: dict[int, ContextSchemaEpisode] = {}
    for episode in holdout:
        if episode.variant == "plain" and episode.schema_id not in by_schema:
            by_schema[episode.schema_id] = episode
    if 0 not in by_schema or 1 not in by_schema:
        raise InvalidConfigError("donor test needs a plain holdout episode for each schema")
    s_a = form_s_state(chassis, by_schema[0])
    s_b = form_s_state(chassis, by_schema[1])
    recipient = chassis.state.clone()
    probe = context_ids(by_schema[0].probe_token)
    _ = chassis.decoder.forward(probe)
    rows: list[dict[str, Any]] = []

    def _row(donor: ContextState, expected: int, kind: str, seed: int) -> dict[str, Any]:
        before = e_hash(recipient)
        swapped = replace_component(recipient, S=donor.clone())
        after = e_hash(swapped)
        logits = module.readout.logits(donor.hidden)
        pred = int(logits.argmax().item())
        return {
            "kind": kind,
            "expected_schema": expected,
            "predicted": pred,
            "correct": int(pred == expected),
            "e_hash_before": before,
            "e_hash_after": after,
            "e_hash_unchanged": int(before == after),
            "seed": seed,
            "logit_0": float(logits[0].item()),
            "logit_1": float(logits[1].item()),
            "probe_token": int(by_schema[0].probe_token),
        }

    rows.append(_row(s_a, 0, "valid_S_A", by_schema[0].seed))
    rows.append(_row(s_b, 1, "valid_S_B", by_schema[1].seed))
    rows.append(_row(sham_state(s_a, seed=7), 0, "sham_vs_A", 7))
    rows.append(_row(sham_state(s_b, seed=11), 1, "sham_vs_B", 11))
    rows.append(_row(ContextState(hidden=torch.zeros_like(s_a.hidden)), 0, "zero_S", 0))
    g = torch.Generator().manual_seed(19)
    rows.append(
        _row(
            ContextState(hidden=torch.randn(s_a.hidden.shape, generator=g)),
            0,
            "random_S",
            19,
        )
    )
    for si, sham_seed in enumerate(range(13, 29)):
        template = s_a if si % 2 == 0 else s_b
        expected = 0 if si % 2 == 0 else 1
        rows.append(
            _row(sham_state(template, seed=sham_seed), expected, f"sham_vs_{expected}", sham_seed)
        )
    for episode in holdout:
        if episode.variant != "plain":
            continue
        if episode is by_schema[episode.schema_id]:
            continue
        donor = form_s_state(chassis, episode)
        rows.append(_row(donor, episode.schema_id, f"valid_S_{episode.schema_id}", episode.seed))
    return rows


def _accuracy(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(int(r["correct"]) for r in rows) / float(len(rows))


def _weighted_mean(rows: list[dict[str, Any]], key: str, *, n_key: str = "n") -> float:
    total_n = sum(int(r[n_key]) for r in rows)
    if total_n <= 0:
        return 0.0
    return sum(float(r[key]) * int(r[n_key]) for r in rows) / float(total_n)


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
    router_path: Path,
    cpsi_path: Path,
    s_static_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_g01_d01f2_s01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    state = load_state(snapshot)
    if state.E is None or state.S is None:
        raise InvalidConfigError("restore snapshot missing E or S")
    if native_4096_present(state):
        raise InvalidConfigError("restored E has native 4096-d tensors")
    router = IndependentScoreTopKRouter(
        hidden_dim=CANONICAL_E_DIM, n_slots=cfg.chassis.episodic.n_slots, top_k=1
    )
    router.load_state_dict(torch.load(router_path, map_location="cpu", weights_only=True))
    chassis = build_s01_chassis(cfg, decoder, pca, alt_b, router=router, state=state)
    chassis.freeze_router()
    load_frozen_c01_cpsi(chassis, cpsi_path)
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("restore worker missing GDN2")
    from safetensors.torch import load_file

    chassis.context.load_state_dict(load_file(str(s_static_path), device="cpu"))
    chassis.context.freeze_query_bias()
    loaded_hash = hash_state(chassis.state)
    loaded_e = e_hash(chassis.state)
    loaded_s = s_hash(chassis.state)
    from pom_resa_full.interventions.restore import SNAPSHOT_INPUT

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
        "restored_state_hash": loaded_hash,
        "restored_e_hash": loaded_e,
        "restored_s_hash": loaded_s,
        "after_probe_state_hash": hash_state(chassis.state),
        "hidden_carriers": carriers,
        "native_4096_present": native_4096_present(chassis.state),
        "compact_bytes": compact_es_bytes(chassis.state),
        "pca_sha256": pca.w_down_sha256(),
        "alt_b_sha256": alt_b.w_down_sha256(),
        "predicted": int(logits[0, -1].argmax().item()),
        "unrelated_predicted": unrelated_pred,
        "s_readout_predicted": s_pred,
        "received_provenance": False,
        "received_prior_tokens": False,
        "received_old_kv": False,
        "received_transcript": False,
        "received_optimizer": False,
        "received_context_label": False,
        "use_cache": False,
    }
    torch.save(logits.detach().cpu(), out_dir_path / "logits.pt")
    write_json(out_dir_path / "worker_result.json", result)
    decoder.assert_still_frozen()
    return result


def run_g01_d01f2_s01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_s01_provenance()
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
    out = out_dir()
    sealed_dirs = {
        D01F2_DIR_NAME,
        D01F2_D01_DIR_NAME,
        R01_DIR_NAME,
        E01_DIR_NAME,
        C01_DIR_NAME,
    }
    if out.name in sealed_dirs:
        raise InvalidConfigError("refusing to write into a sealed historical directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    training_policy = freeze_training_policy()
    pass_thresholds = freeze_pass_thresholds()
    generator = freeze_generator_registration()
    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": "qualify Qwen3-8B compact S context/access-state portability",
        "entry_gate": C01_CLASS_A,
        "c01_evidence_commit": C01_EVIDENCE_COMMIT,
        "c01_report_commit": identity["c01_report_commit"],
        "does_not_train_fevg": True,
        "does_not_train_governance": True,
        "does_not_enable_s_to_e_context_gate": True,
        "does_not_migrate": True,
        "does_not_activate_f": True,
        "does_not_activate_learned_f07": True,
        "does_not_activate_p_sep": True,
        "does_not_install_schema_0_3": True,
        "does_not_open_61000": True,
        "does_not_use_62000_63999": True,
        "does_not_freeze_release_candidate": True,
        "does_not_implement_f12": True,
        "does_not_run_memorytrap_training": True,
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "learned_router_utility_earned": False,
        "training_policy": training_policy,
        "pass_thresholds": pass_thresholds,
        "generator": generator,
        "allowed_classes": list(ALLOWED_CLASSES),
        "capability_if_pass": CAPABILITY_LABEL,
        "does_not_test_s_conditioned_e_retrieval": True,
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
    router_digest = sha256_file(e01_router_path())
    if router_digest != EXPECTED_E01_ROUTER_SHA256:
        raise InvalidConfigError("frozen E01 router hash drifted")
    cpsi_digest = sha256_file(c01_cpsi_path())
    if cpsi_digest != EXPECTED_C01_CPSI_SHA256:
        raise InvalidConfigError("frozen C01 Cpsi hash drifted")
    write_json(
        out / "c01_pin.json",
        {
            "c01_evidence_commit": C01_EVIDENCE_COMMIT,
            "c01_report_commit": identity["c01_report_commit"],
            "primary": C01_CLASS_A,
            "cpsi_sha256": cpsi_digest,
            "cpsi_path": str(c01_cpsi_path()),
            "learned_cpsi_parameter_utility": "NOT_EARNED",
            "learned_router_utility_earned": False,
            "router_sha256": router_digest,
            "key_pca_w_down_sha256": pca.w_down_sha256(),
            "alt_b_w_down_sha256": alt_b.w_down_sha256(),
            "encode_value_scale": SEALED_VALUE_SCALE,
            "address": "cosine_top1_v1",
            "reader": R01_CLASS_A,
            "writer": E01_CLASS_A,
            "backbone": pin_payload(),
            "s_hidden_dim": S_HIDDEN_DIM,
            "s_dtype": "float32",
        },
    )

    tokenizer = _qwen3_8b_tokenizer()
    blocked = blocked_tokens(r01_path=r01_holdout_path(), tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    train_pool = sample_pool(
        eligible=eligible,
        seed_hex=s01_seed(TRAINING_DEV_OFFSET, namespace=S01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=set(),
    )
    used = set(train_pool)
    hold_pool = sample_pool(
        eligible=eligible,
        seed_hex=s01_seed(GOVERNING_SEED_OFFSET, namespace=S01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(hold_pool)
    geom_pool = sample_pool(
        eligible=eligible,
        seed_hex=s01_seed(GEOMETRY_DEV_OFFSET, namespace=S01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    _ = geom_pool
    assignment = assign_context_tokens(train_pool=train_pool, hold_pool=hold_pool)
    generator = freeze_generator_registration(assignment)
    registration["generator"] = generator
    write_json(out / "registration.json", registration)

    cfg = load_g01_d01f2_s01_config(config_path())
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("writer value_scale drifted from sealed 50")
    if int(cfg.chassis.context.hidden_dim) != S_HIDDEN_DIM:
        raise InvalidConfigError("S.hidden dim drifted from 32")
    if bool(cfg.chassis.flags.enable_context_gate):
        raise InvalidConfigError("S01 must keep context gate OFF")
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    backbone_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    chassis = build_s01_chassis(cfg, decoder, pca, alt_b)
    load_frozen_e01_router(chassis, e01_router_path())
    load_frozen_c01_cpsi(chassis, c01_cpsi_path())
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("S01 chassis missing GDN2")
    contract = audit_s_carrier(chassis.context)
    write_json(out / "s_state_contract.json", contract)
    s_contract_ok = bool(contract["contract_ok"])

    write_json(out / "s_training_manifest.json", training_policy)
    tbptt = build_tbptt()
    if int(tbptt.horizon) != 1:
        raise InvalidConfigError("S01 TBPTT horizon must remain 1")
    dev_eps = iter_s01_dev_episodes(assignment, seed=cfg.training.seed)
    hold_eps = iter_s01_holdout_episodes(assignment)
    curves = train_s(
        chassis,
        dev_eps,
        lr=cfg.training.s_lr,
        n_epochs=cfg.training.n_epochs,
        seed=cfg.training.seed,
    )
    training_policy_out = dict(training_policy)
    training_policy_out["development_curves"] = curves
    training_policy_out["n_dev_episodes"] = len(dev_eps)
    training_policy_out["n_holdout_episodes"] = len(hold_eps)
    trainable_n = sum(p.numel() for p in chassis.context.operator_parameters() if p.requires_grad)
    frozen_q = sum(p.numel() for p in chassis.context.W_q.parameters())
    training_policy_out["trainable_parameter_count"] = int(trainable_n)
    training_policy_out["frozen_query_bias_parameter_count"] = int(frozen_q)
    write_json(out / "s_training_manifest.json", training_policy_out)

    s_path = out / S_STATIC_NAME
    save_file(chassis.context.state_dict(), str(s_path))
    s_static_sha = sha256_file(s_path)

    geometry = s_geometry(chassis, hold_eps, cfg)
    labeled_hold = [(ep.schema_id, form_s_tensor(chassis, ep).detach().cpu()) for ep in hold_eps]
    geometry["flattened_probe_accuracy_diagnostic"] = flattened_probe_accuracy(labeled_hold)
    write_json(out / "s_geometry.json", geometry)

    on_rows = readout_rows(chassis, hold_eps, condition="s_on", mutate="formed")
    zero_rows = readout_rows(chassis, hold_eps, condition="s_zeroed", mutate="zero")
    rand_rows = readout_rows(chassis, hold_eps, condition="s_randomized", mutate="random")
    sham_read_rows = readout_rows(chassis, hold_eps, condition="matched_sham", mutate="sham")
    readout_all = on_rows + zero_rows + rand_rows + sham_read_rows
    _write_csv(out / "s_readout.csv", readout_all)
    on_summary = confusion_and_per_context(on_rows)
    readout_acc = float(on_summary["accuracy"])
    readout_ok = readout_acc >= cfg.thresholds.squal_readout_min_accuracy
    donor_acc = 0.0
    sham_acc = 1.0
    empty_acc = 0.0
    basic_on = 0.0
    similar_on = 0.0
    rev_on = 0.0
    basic_off = 0.0
    similar_off = 0.0
    rev_off = 0.0

    donor_ok: bool | None = None
    empty_e_ok: bool | None = None
    basic_e_ok: bool | None = None
    restore_ok: bool | None = None
    canary: dict[str, Any] = {"selective_pass": False, "classification": "not_run"}
    donor_table: list[dict[str, Any]] = []
    empty_rows: list[dict[str, Any]] = []
    regression_rows: list[dict[str, Any]] = []
    restore: dict[str, Any] = {"ran": False}
    qualifying_state: IntegratedMemoryState | None = None
    hidden_carrier = bool(chassis.hidden_carrier_scan())
    native = native_4096_present(chassis.state)
    compact_live = compact_es_bytes(chassis.state)
    compact_ok = compact_live <= HARD_CEILING_BYTES and not native and s_contract_ok

    if readout_ok:
        chassis.reset_episodic()
        occupy = make_pool_bindings(1, hold_pool, offset=0)
        with allow_e_writes(chassis):
            write_cpsi_event(chassis, occupy[0])
        donor_table = donor_rows(chassis, hold_eps)
        valid = [r for r in donor_table if str(r["kind"]).startswith("valid_")]
        sham = [r for r in donor_table if str(r["kind"]).startswith("sham_")]
        donor_acc = _accuracy(valid)
        sham_acc = _accuracy(sham)
        e_hash_ok = all(int(r["e_hash_unchanged"]) == 1 for r in donor_table)
        donor_ok = (
            donor_acc >= cfg.thresholds.squal_donor_min_accuracy
            and sham_acc <= cfg.thresholds.squal_sham_max_accuracy
            and e_hash_ok
        )
        _write_csv(out / "s_donor_swap.csv", donor_table)

        chassis.reset_episodic()
        empty_rows = readout_rows(chassis, hold_eps, condition="empty_e", mutate="formed")
        empty_acc = _accuracy(empty_rows)
        occupied = (
            int(chassis.state.E.occupancy.sum().item()) if chassis.state.E is not None else -1
        )
        empty_e_ok = empty_acc >= cfg.thresholds.squal_readout_min_accuracy and occupied == 0
        for row in empty_rows:
            row["e_occupied"] = occupied
            row["writes_frozen"] = bool(chassis.effective_flags().freeze_E_writes)
        _write_csv(out / "empty_e_independence.csv", empty_rows)

        from pom_resa_full.config import load_phase_e_config
        from pom_resa_full.g01_d01f2_e01 import config_path as e01_config_path

        e01_cfg = load_phase_e_config(e01_config_path())
        r01_bindings = load_r01_holdout_bindings(path=r01_holdout_path())
        formed_s = form_s_state(
            chassis, next(ep for ep in hold_eps if ep.variant == "plain" and ep.schema_id == 0)
        )
        chassis.state = replace_component(chassis.state, S=formed_s)
        canary = oracle_canary(chassis, pca, alt_b, e01_cfg, r01_bindings)
        write_json(out / "oracle_reader_regression.json", canary)

        e01_hold_pool = rebuild_e01_holdout_pool(tokenizer)
        e01_hold_eps = e01_iter_holdout(e01_hold_pool)
        c01_hold_eps = iter_holdout_revision_episodes(rebuild_c01_holdout_pool(tokenizer))

        def _eval_e(
            active_s: ContextState | None, label: str
        ) -> tuple[list[dict[str, Any]], float, float, float]:
            fallback = ContextState(hidden=torch.zeros(S_HIDDEN_DIM))
            chassis.state = replace_component(
                chassis.state,
                S=active_s if active_s is not None else fallback,
            )
            basic: list[dict[str, Any]] = []
            similar: list[dict[str, Any]] = []
            for episode in e01_hold_eps:
                if episode.variant == "plain" and episode.n_bindings in BASIC_E_LOADS:
                    run_episode_writes(
                        chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
                    )
                    probed = probe_episode(chassis, episode)
                    basic.append(
                        {
                            "condition": label,
                            "kind": "basic_e",
                            "n_bindings": episode.n_bindings,
                            "variant": episode.variant,
                            "accuracy": probed["accuracy"],
                            "n": probed["n"],
                        }
                    )
                if episode.variant == "similar_key" and episode.n_bindings == 8:
                    run_episode_writes(
                        chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
                    )
                    probed = probe_episode(chassis, episode)
                    similar.append(
                        {
                            "condition": label,
                            "kind": "similar_key_n8",
                            "n_bindings": episode.n_bindings,
                            "variant": episode.variant,
                            "accuracy": probed["accuracy"],
                            "n": probed["n"],
                        }
                    )
            rev_rows: list[dict[str, Any]] = []
            for episode in c01_hold_eps:
                if episode.variant == "revision" and episode.n_bindings in (1, 4, 8):
                    result = run_cpsi_episode(chassis, episode)
                    rev_rows.append(
                        {
                            "condition": label,
                            "kind": "c01_revision",
                            "n_bindings": episode.n_bindings,
                            "variant": episode.variant,
                            "accuracy": result["accuracy"],
                            "n": result["n"],
                        }
                    )
            b_acc = _weighted_mean(basic, "accuracy") if basic else 0.0
            s_acc = _weighted_mean(similar, "accuracy") if similar else 0.0
            r_acc = _weighted_mean(rev_rows, "accuracy") if rev_rows else 0.0
            return basic + similar + rev_rows, b_acc, s_acc, r_acc

        zero_s = ContextState(hidden=torch.zeros(S_HIDDEN_DIM, dtype=torch.float32))
        with allow_e_writes(chassis):
            rows_active, basic_on, similar_on, rev_on = _eval_e(formed_s, "s_active")
            rows_zero, basic_off, similar_off, rev_off = _eval_e(zero_s, "s_zero")
        regression_rows = rows_active + rows_zero
        _write_csv(out / "e_cpsi_regression.csv", regression_rows)
        drop_ok = (
            (basic_off - basic_on) <= 0.05
            and (similar_off - similar_on) <= 0.05
            and (rev_off - rev_on) <= 0.05
        )
        basic_e_ok = (
            basic_on >= BASIC_E_MIN
            and similar_on >= SIMILAR_KEY_N8_MIN
            and rev_on >= 0.75
            and drop_ok
            and bool(canary.get("selective_pass"))
        )

        chassis.reset_episodic()
        chassis.reset_context()
        pair = make_pool_bindings(1, hold_pool, offset=4)
        revised = BindingEvent(
            cue_token=pair[0].cue_token,
            answer_token=hold_pool[min(16, len(hold_pool) - 1)],
            role="revision",
        )
        with allow_e_writes(chassis):
            write_cpsi_event(chassis, pair[0])
            write_cpsi_event(chassis, revised)
        s_hist = form_s_state(
            chassis, next(ep for ep in hold_eps if ep.variant == "plain" and ep.schema_id == 0)
        )
        chassis.state = replace_component(chassis.state, S=s_hist)
        qualifying_state = chassis.state.clone()
        compact_live = compact_es_bytes(qualifying_state)
        native = native_4096_present(qualifying_state)
        compact_ok = compact_live <= HARD_CEILING_BYTES and not native and s_contract_ok

        cue = context_ids(revised.cue_token)
        unrelated = BindingEvent(
            cue_token=hold_pool[min(32, len(hold_pool) - 1)],
            answer_token=hold_pool[min(48, len(hold_pool) - 1)],
        )
        unrelated_cue = context_ids(unrelated.cue_token)
        parent_logits = chassis.probe(cue)
        parent_unrelated = int(chassis.probe(unrelated_cue)[0, -1].argmax().item())
        parent_s_pred = int(chassis.context.readout.predict(s_hist.hidden))
        parent_e_pred = int(parent_logits[0, -1].argmax().item())
        parent_hash = hash_state(qualifying_state)
        parent_e = e_hash(qualifying_state)
        parent_s = s_hash(qualifying_state)
        snap = out / "restore" / "snapshot"
        write_restore_snapshot(
            snap, state=qualifying_state, input_ids=cue, logits=parent_logits, backbone_state=None
        )
        torch.save(unrelated_cue.detach().cpu(), snap / "unrelated_input.pt")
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
                "g01-d01f2-s01-restore-worker",
                "--snapshot",
                str(snap),
                "--alt-b",
                str(alt_b_path),
                "--pca",
                str(pca_path),
                "--router",
                str(e01_router_path()),
                "--cpsi",
                str(c01_cpsi_path()),
                "--s-static",
                str(s_path),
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
        s_ok = worker["restored_s_hash"] == parent_s
        behavior_ok = int(worker.get("predicted", -1)) == parent_e_pred
        unrelated_ok = int(worker.get("unrelated_predicted", -2)) == parent_unrelated
        s_end_ok = int(worker.get("s_readout_predicted", -1)) == parent_s_pred
        revised_persists = parent_e_pred == revised.answer_token and behavior_ok
        logits_ok = float(logit_cmp["max_abs"]) <= cfg.thresholds.restore_logits_max_abs
        no_carriers = list(worker["hidden_carriers"]) == []
        restore_ok = bool(
            hash_ok
            and e_ok
            and s_ok
            and behavior_ok
            and unrelated_ok
            and s_end_ok
            and revised_persists
            and logits_ok
            and no_carriers
            and int(worker["pid"]) != parent_pid
            and not worker.get("native_4096_present")
            and not worker.get("received_provenance")
            and worker.get("after_probe_state_hash") == parent_hash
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
            "parent_e_pred": parent_e_pred,
            "worker_e_pred": worker.get("predicted"),
            "parent_s_pred": parent_s_pred,
            "worker_s_pred": worker.get("s_readout_predicted"),
            "parent_unrelated_pred": parent_unrelated,
            "worker_unrelated_pred": worker.get("unrelated_predicted"),
            "revised_answer_persists": revised_persists,
            "contextual_endpoint_matches": s_end_ok,
            "e_episodic_endpoint_matches": behavior_ok,
            "logits_max_abs": logit_cmp["max_abs"],
            "hidden_carriers_worker": worker["hidden_carriers"],
            "native_4096_present": worker["native_4096_present"],
            "received_provenance": worker.get("received_provenance"),
        }
        decoder = build_qwen3_8b(cfg.chassis.backbone)
        chassis = build_s01_chassis(cfg, decoder, pca, alt_b)
        load_frozen_e01_router(chassis, e01_router_path())
        load_frozen_c01_cpsi(chassis, c01_cpsi_path())
        from safetensors.torch import load_file as load_sft

        if not isinstance(chassis.context, GDN2ContextState):
            raise InvalidConfigError("rebuilt chassis missing GDN2")
        chassis.context.load_state_dict(load_sft(str(s_path), device="cpu"))
        chassis.context.freeze_query_bias()
        chassis.state = qualifying_state
    else:
        _write_csv(out / "s_donor_swap.csv", [])
        _write_csv(out / "empty_e_independence.csv", [])
        _write_csv(out / "e_cpsi_regression.csv", [])
        write_json(out / "oracle_reader_regression.json", canary)

    after_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    if after_hash != backbone_hash:
        hidden_carrier = True
    decoder.assert_still_frozen()

    census_state_obj = qualifying_state if qualifying_state is not None else chassis.state
    census = census_state(
        census_state_obj,
        snapshot_dir=(
            out / "restore" / "snapshot" if (out / "restore" / "snapshot").is_dir() else None
        ),
        undeclared=chassis.hidden_carrier_scan(),
        hidden_carrier_scan="FAIL" if hidden_carrier else "PASS_declared_only",
    )
    prospective = prospective_tensor_bytes(
        n_slots=CANONICAL_N_SLOTS,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
        s_dim=CANONICAL_S_DIM,
        kv_dtype=torch.bfloat16,
        context_dim=0,
    )
    compact_audit = {
        "inherited_e_logical_bytes": inherited_compact_bytes(census_state_obj),
        "s_logical_bytes": (
            logical_bytes(census_state_obj.S.hidden) if census_state_obj.S is not None else 0
        ),
        "f_logical_bytes": 0,
        "r_state_logical_bytes": 0,
        "total_logical_bytes": compact_es_bytes(census_state_obj),
        "prospective_e_bytes": prospective["E_total"],
        "prospective_s_bytes": prospective["S.hidden"],
        "prospective_total": prospective["E_total"] + prospective["S.hidden"],
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "compact_ok": compact_ok,
        "kv_dtype": "bfloat16",
        "s_dtype": "float32",
        "s_static_weights_are_not_trajectory_state": True,
        "no_e_context_signature": True,
        "schema_0_3_installed": False,
        "recomputed_from_actual_tensors": True,
        "expected_order_bytes": 131584,
        "do_not_copy_131584_blindly": True,
    }
    write_json(out / "compact_boundary_audit.json", compact_audit)
    write_json(out / "state_census.json", census.as_dict())
    write_json(
        out / "hidden_carrier_audit.json",
        {
            "hidden_carrier_found": hidden_carrier,
            "hidden_carrier_scan": "FAIL" if hidden_carrier else "PASS_declared_only",
            "native_4096_present": native,
            "backbone_hash_before": backbone_hash,
            "backbone_hash_after": after_hash,
            "s_extra_recurrent": contract["extra_recurrent_variables"],
            "allowed_s_tensors": list(ALLOWED_S_TENSORS),
        },
    )
    write_json(out / "restore_replay.json", restore)
    write_json(
        out / "s_off_comparator.json",
        {
            "same_static_checkpoint": True,
            "s_static_sha256": s_static_sha,
            "s_static_path": str(s_path),
            "e_cpsi_reader_writer_router_identical": True,
            "only_s_causal_influence_removed": True,
            "s_bypass": "S.hidden zeroed; context gate remains OFF",
            "required_later_for_governance_ablations": True,
            "s_not_claimed_necessary_merely_because_it_exists": True,
            "s_earns_active_role_only_through": [
                "deployed readout discrimination",
                "valid donor causal use",
                "hard-boundary persistence",
            ],
        },
    )

    primary = classify_s01(
        hidden_carrier=hidden_carrier,
        native_4096=native,
        compact_ok=compact_ok,
        s_contract_ok=s_contract_ok,
        readout_ok=readout_ok,
        donor_ok=donor_ok,
        empty_e_ok=empty_e_ok,
        basic_e_ok=basic_e_ok,
        restore_ok=restore_ok,
    )
    a_requirements = {
        "s_hidden_exactly_32_float32": s_contract_ok
        and int(chassis.context.state_dim) == S_HIDDEN_DIM,  # type: ignore[union-attr]
        "complete_s_carrier_census_clean": s_contract_ok and not hidden_carrier,
        "deployed_heldout_readout_ge_0_875": readout_ok,
        "valid_s_donor_ge_0_875": bool(donor_ok),
        "sham_le_0_625": bool(donor_ok),
        "e_held_fixed_during_donor_swap": bool(donor_ok),
        "s_forms_reads_with_empty_e": bool(empty_e_ok),
        "r01_selective_pass_intact": bool(canary.get("selective_pass")),
        "e01_basic_binding_intact": bool(basic_e_ok) and basic_on >= BASIC_E_MIN,
        "c01_revision_intact": bool(basic_e_ok) and rev_on >= 0.75,
        "no_s_conditioned_e_retrieval_claimed": True,
        "fresh_process_es_restore": bool(restore.get("ok")),
        "compact_le_262144": compact_ok,
        "hidden_carrier_audit_clean": not hidden_carrier,
        "backbone_hash_unchanged": after_hash == backbone_hash,
        "context_gate_off": not bool(cfg.chassis.flags.enable_context_gate),
    }
    if primary == CLASS_A and not all(a_requirements.values()):
        primary = CLASS_C if donor_ok is False else CLASS_D
    scientific = {
        "primary": primary,
        "allowed_classes": list(ALLOWED_CLASSES),
        "a_requirements": a_requirements,
        "capability_label": CAPABILITY_LABEL if primary == CLASS_A else None,
        "forbidden_labels": [
            "contextual retrieval",
            "semantic world model",
            "S-conditioned episodic retrieval",
            "governance",
            "memory-use policy",
        ],
        "readout_accuracy": readout_acc,
        "readout_confusion": on_summary,
        "donor_accuracy": donor_acc if readout_ok else None,
        "sham_accuracy": sham_acc if readout_ok else None,
        "empty_e_readout_accuracy": empty_acc if readout_ok else None,
        "s_geometry_warning": geometry.get("s_geometry_warning"),
        "effective_rank": geometry.get("effective_rank"),
        "basic_e_s_active": basic_on if readout_ok else None,
        "basic_e_s_zero": basic_off if readout_ok else None,
        "similar_key_n8_s_active": similar_on if readout_ok else None,
        "c01_revision_s_active": rev_on if readout_ok else None,
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "learned_router_utility_earned": False,
        "canary": canary.get("classification"),
        "restore_ok": restore.get("ok"),
        "compact_bytes": compact_es_bytes(census_state_obj),
        "s_static_sha256": s_static_sha,
        "opened_61000": False,
        "trained_fevg": False,
        "trained_governance": False,
        "s_to_e_context_gate": False,
        "migrated": False,
        "schema_0_3_installed": False,
        "p_sep": False,
        "f_activated": False,
        "c01_report_commit": identity["c01_report_commit"],
        "c01_evidence_commit": C01_EVIDENCE_COMMIT,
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
        "failed_run_compute_hours": 0.0 if readout_ok else wall / 3600.0,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "charged_usd_not_estimated": True,
        "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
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
        "readout_accuracy": readout_acc,
        "donor_accuracy": donor_acc if readout_ok else None,
        "sham_accuracy": sham_acc if readout_ok else None,
        "empty_e_readout_accuracy": empty_acc if readout_ok else None,
        "s_geometry_warning": geometry.get("s_geometry_warning"),
        "capability_label": CAPABILITY_LABEL if primary == CLASS_A else None,
        "learned_cpsi_parameter_utility": "NOT_EARNED",
        "learned_router_utility_earned": False,
        "compact_bytes": compact_es_bytes(census_state_obj),
        "restore_ok": restore.get("ok"),
        "canary": canary.get("classification"),
        "c01_report_commit": identity["c01_report_commit"],
        "opened_61000": False,
        "trained_fevg": False,
        "s_to_e_context_gate": False,
        "wall_time_s": wall,
    }
    write_json(out / "summary.json", summary)
    records = [
        file_record(out / name, git_tracked=True)
        for name in REQUIRED_ARTIFACTS
        if (out / name).is_file()
    ]
    records.append(
        {
            **file_record(s_path, git_tracked=False),
            "role": "static_s_gdn2_readout_checkpoint",
            "sha256": s_static_sha,
        }
    )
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
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F2-S01 local Qwen3-8B S context portability; USD not estimated"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "primary": primary}


def main() -> int:
    payload = run_g01_d01f2_s01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
