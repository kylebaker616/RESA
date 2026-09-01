"""G01-D01F2-C01: Qwen3-8B Cpsi / selective revision portability qualification.

Ports historical F04 near-identical-key match-and-overwrite onto the frozen
R01 reader and E01 DualProjected writer. Does not train FEVG, migrate
canonical RESA, activate S/F/learned F07/P_sep, install schema 0.3, open
61000, or implement F12.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.projected_reader import DualProjectedMatchedKVWriter
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b, pin_payload
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    CANONICAL_N_SLOTS,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
    tensor_sha256,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import ChassisConfig, PhaseCConfig, load_g01_d01f2_c01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.cpsi_match_geometry import (
    MATCH_MIN_COSINE,
    freeze_cpsi_match_thresholds,
    run_cpsi_match_geometry,
)
from pom_resa_full.eval.oracle_payload import permute_values
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    BASIC_E_LOADS,
    C01_DEV_NAMESPACE,
    C01_HOLDOUT_NAMESPACE,
    GEOMETRY_DEV_OFFSET,
    GOVERNING_SEED_OFFSET,
    N_POOL,
    REVISION_LOADS,
    REVISION_VARIANTS,
    TRAINING_DEV_OFFSET,
    blocked_tokens,
    c01_seed,
    freeze_generator_registration,
    geometry_bindings,
    iter_dev_revision_episodes,
    iter_holdout_revision_episodes,
    sample_pool,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    E01_DEV_NAMESPACE,
    E01_HOLDOUT_NAMESPACE,
    e01_seed,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    GEOMETRY_DEV_OFFSET as E01_GEOM,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    GOVERNING_SEED_OFFSET as E01_GOV,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    TRAINING_DEV_OFFSET as E01_TRAIN,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    iter_holdout_episodes as e01_iter_holdout,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    sample_pool as e01_sample_pool,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    eligible_token_ids,
    load_r01_holdout_bindings,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    CLASS_C as D01F2_CLASS_C,
)
from pom_resa_full.g01_d01f2 import (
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
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, substitute_slot
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.memory.consolidator import (
    FixedRawCommit,
    LearnedBoundaryConsolidator,
    occupied_key_cosines,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state, hash_tensor
from pom_resa_full.state.schema import IntegratedMemoryState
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
from pom_resa_full.training.tbptt import build_tbptt

WORK_PACKAGE = "G01-D01F2-C01"
DIR_NAME = "G01_D01F2_C01_8B_Cpsi"
E01_EVIDENCE_COMMIT = "e56fb375dabcc73e628c05bec3f10e634d9db9f1"
E01_REPORT_SUBJECT = "docs(G01-D01F2-E01): record 8B episodic writer qualification"
EXPECTED_E01_ROUTER_SHA256 = "e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a"
HISTORICAL_MATCH_SCALE = 10000.05859375
HISTORICAL_MATCH_BIAS = -9994.94140625
HISTORICAL_RESIDUAL_SCALE = 0.0
E01_SIMILAR_KEY_N8_FLOOR = 0.75
SIMILAR_KEY_N8_MIN = 0.70
BASIC_E_MIN = 0.95

CLASS_A = "8B_CPSI_REVISION_PORTABILITY_PASS"
CLASS_B = "8B_CPSI_MATCH_GEOMETRY_BLOCKED"
CLASS_C = "8B_CPSI_NO_LIFT_OVER_RAW"
CLASS_D = "8B_CPSI_BASIC_BINDING_REGRESSION"
CLASS_E = "8B_CPSI_NONLOCAL_OR_GLOBAL_REWRITE"
CLASS_F = "8B_CPSI_COMPACT_RESTORE_FAILURE"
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
    "e01_pin.json",
    "cpsi_training_manifest.json",
    "match_geometry.json",
    "revision_results.csv",
    "cpsi_lesion.csv",
    "raw_commit_baseline.csv",
    "exception_results.csv",
    "locality_results.csv",
    "basic_e_regression.csv",
    "similar_key_regression.csv",
    "slot_interventions.csv",
    "provenance_audit.json",
    "compact_boundary_audit.json",
    "restore_replay.json",
    "oracle_reader_regression.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "resource_snapshot.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_c01.yaml"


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


def discover_e01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{E01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == E01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != E01_EVIDENCE_COMMIT:
                raise InvalidConfigError("E01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("E01 report commit not found above the evidence parent")


def assert_c01_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != FEASIBILITY_BRANCH:
        raise InvalidConfigError(f"expected {FEASIBILITY_BRANCH}, found {branch}")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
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
        "lr": 0.001,
        "cpsi_lr": 0.001,
        "scheduler": "none",
        "max_steps": "one_pass_registered_dev_episodes",
        "batch": 1,
        "microbatch": 1,
        "training_seed": 0,
        "episodes_per_load": 2,
        "curriculum_loads": list(REVISION_LOADS),
        "curriculum_variants": list(REVISION_VARIANTS),
        "checkpoint_selection_rule": "last_registered_training_step",
        "early_stop_rule": "none",
        "tbptt_horizon": tbptt.horizon,
        "detach_sites": list(tbptt.detach_sites),
        "gate_aux_weight": 1.0,
        "trainable": "LearnedBoundaryConsolidator.match_scale/match_bias/residual_scale only",
        "cpsi_trainable_parameter_count": 3,
        "threshold_fixed_at": MATCH_MIN_COSINE,
        "historical_init": {
            "match_scale": HISTORICAL_MATCH_SCALE,
            "match_bias": HISTORICAL_MATCH_BIAS,
            "residual_scale": HISTORICAL_RESIDUAL_SCALE,
            "match_min_cosine": MATCH_MIN_COSINE,
        },
        "frozen": ["backbone", "reader", "key_pca", "alt_b", "e_writer", "router"],
        "does_not_train_against_future_probe_identity": True,
        "historical_f04_policy": True,
        "learned_router_utility_earned": False,
    }


def freeze_pass_thresholds() -> dict[str, Any]:
    return {
        "frozen_before_holdout_inspection": True,
        "match_min_cosine": MATCH_MIN_COSINE,
        "revision_min_accuracy": 0.75,
        "revision_min_lift_vs_raw": 0.25,
        "lesion_min_drop": 0.25,
        "exception_non_degraded_vs_raw": True,
        "unrelated_max_drop": 0.05,
        "basic_e_regression_min_accuracy": BASIC_E_MIN,
        "similar_key_n8_prior_floor": E01_SIMILAR_KEY_N8_FLOOR,
        "similar_key_n8_min_accuracy": SIMILAR_KEY_N8_MIN,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "max_touched": 1,
        "revision_metric_variants": [
            "revision",
            "conflict",
            "delayed_correction",
            "partial_cue_update",
        ],
    }


def classify_c01(
    *,
    hidden_carrier: bool,
    native_4096: bool,
    compact_ok: bool,
    geometry_blocked: bool,
    restore_ok: bool | None,
    nonlocal_writes: bool,
    basic_e_ok: bool | None,
    revision_gate_ok: bool | None,
) -> str:
    if hidden_carrier or native_4096 or not compact_ok:
        return CLASS_G
    if geometry_blocked:
        return CLASS_B
    if restore_ok is False:
        return CLASS_F
    if nonlocal_writes:
        return CLASS_E
    if basic_e_ok is False:
        return CLASS_D
    if revision_gate_ok is False:
        return CLASS_C
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    return {
        "primary": primary,
        "authorizes_s_context_access_portability": primary == CLASS_A,
        "authorizes_fevg_training": False,
        "authorizes_canonical_migration": False,
        "authorizes_schema_0_3": False,
        "authorizes_f12": False,
        "authorizes_memorytrap_training": False,
        "next_dependency_if_pass": "S context/access portability, not governance/FEVG",
        "return_for_external_review": primary == CLASS_A,
        "does_not_mean_learned_cpsi_parameters_are_uniquely_necessary": True,
    }


def _weighted_mean(rows: list[dict[str, Any]], key: str, *, n_key: str = "n") -> float:
    total_n = sum(int(r[n_key]) for r in rows)
    if total_n <= 0:
        return 0.0
    return sum(float(r[key]) * int(r[n_key]) for r in rows) / float(total_n)


def _filter_metric_rows(
    rows: list[dict[str, Any]], variants: tuple[str, ...]
) -> list[dict[str, Any]]:
    allowed = set(variants)
    return [r for r in rows if str(r["variant"]) in allowed]


def _slot_hash(episodic: Any, slot: int) -> dict[str, str]:
    payload = {
        "key": hash_tensor(f"E.keys[{slot}]", episodic.keys[slot]),
        "value": hash_tensor(f"E.values[{slot}]", episodic.values[slot]),
        "occupancy": hash_tensor(f"E.occupancy[{slot}]", episodic.occupancy[slot]),
        "strength": hash_tensor(f"E.strength[{slot}]", episodic.strength[slot]),
    }
    if episodic.slot_status is not None:
        payload["slot_status"] = hash_tensor(f"E.slot_status[{slot}]", episodic.slot_status[slot])
    return payload


def build_c01_chassis(
    cfg: PhaseCConfig,
    decoder: Any,
    pca: Any,
    alt_b: Any,
    *,
    router: IndependentScoreTopKRouter | None = None,
    state: IntegratedMemoryState | None = None,
    enable_cpsi: bool = True,
) -> IntegratedChassis:
    spec = _reader_spec(cfg.chassis)
    from pom_resa_full.backbone.projected_reader import DualProjectedGatedResidualInterface

    interface = DualProjectedGatedResidualInterface(spec, pca, alt_b)
    flags = cfg.chassis.flags
    chassis_cfg: ChassisConfig = cfg.chassis
    if not enable_cpsi:
        flags = replace(flags, enable_Cpsi=False)
        chassis_cfg = replace(cfg.chassis, flags=flags)
    chassis = build_chassis(
        chassis_cfg,
        decoder=decoder,
        state=state,
        memory_interface=interface,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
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
    return chassis


def load_frozen_e01_router(chassis: IntegratedChassis, path: Path) -> str:
    if not path.is_file():
        raise InvalidConfigError(f"missing E01 router checkpoint {path}")
    digest = sha256_file(path)
    if digest != EXPECTED_E01_ROUTER_SHA256:
        raise InvalidConfigError("frozen E01 router hash drifted")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("C01 requires IndependentScoreTopKRouter")
    chassis.router.load_state_dict(payload)
    chassis.freeze_router()
    return digest


def _gate_step(
    chassis: IntegratedChassis,
    event_cue: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    gate_weight: float,
) -> float:
    if optimizer is None or not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        return 0.0
    if chassis.state.E is None or float(chassis.state.E.occupancy.sum().item()) <= 0.0:
        return 0.0
    key = chassis.writer.encode_key(chassis.decoder, event_cue)
    cosines = occupied_key_cosines(key, chassis.state.E)
    loss = gate_weight * chassis.consolidator.gate_loss(cosines.max())
    optimizer.zero_grad()
    loss.backward()  # type: ignore[no-untyped-call]
    optimizer.step()
    return float(loss.detach().item())


def write_cpsi_event(
    chassis: IntegratedChassis,
    event: BindingEvent,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    gate_weight: float = 0.0,
) -> dict[str, Any]:
    assert chassis.state.E is not None
    before = chassis.state.E.clone()
    before_hash = hash_state(chassis.state)
    n_slots = int(before.occupancy.numel())
    before_slot_hashes = {i: _slot_hash(before, i) for i in range(n_slots)}
    cue = cue_ids(event)
    gate_loss_val = _gate_step(chassis, cue, optimizer, gate_weight)
    out = chassis.write_binding(cue, event.answer_token)
    assert chassis.state.E is not None
    report = chassis.consolidator.last_report
    touched = set(int(s) for s in report.touched_slots)
    assert_untouched_slots(before, chassis.state.E, touched=touched)
    after_hashes = {i: _slot_hash(chassis.state.E, i) for i in range(n_slots)}
    untouched_ok = all(
        before_slot_hashes[i] == after_hashes[i] for i in range(n_slots) if i not in touched
    )
    decision = "overwrite" if report.revision else "raw_commit"
    chassis.hard_boundary()
    return {
        "role": event.role,
        "cue_token": event.cue_token,
        "answer_token": event.answer_token,
        "state_before_hash": before_hash,
        "state_after_hash": hash_state(chassis.state),
        "matched_slot": report.matched_slot if report.matched_slot is not None else -1,
        "touched_slots": json.dumps(list(report.touched_slots)),
        "n_touched": len(report.touched_slots),
        "key_cosine": report.match_cosine,
        "gate": report.gate,
        "decision": decision,
        "revision": int(report.revision),
        "value_hash_before": before_slot_hashes[report.touched_slots[0]]["value"]
        if report.touched_slots
        else "",
        "value_hash_after": after_hashes[report.touched_slots[0]]["value"]
        if report.touched_slots
        else "",
        "untouched_slots_byte_identical": int(untouched_ok),
        "occupancy_before": json.dumps([float(x) for x in before.occupancy.tolist()]),
        "occupancy_after": json.dumps([float(x) for x in chassis.state.E.occupancy.tolist()]),
        "compact_bytes": inherited_compact_bytes(chassis.state),
        "provenance_appended": report.provenance_appended,
        "gate_loss": gate_loss_val,
        "sanitation": out.sanitation.ok,
        "deterministic_overwrite": int(report.match_cosine >= MATCH_MIN_COSINE),
    }


def run_cpsi_episode(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    gate_weight: float = 0.0,
) -> dict[str, Any]:
    chassis.reset_episodic()
    writes: list[dict[str, Any]] = []
    max_touched = 0
    untouched_ok = True
    for event in episode.bindings:
        row = write_cpsi_event(chassis, event, optimizer=optimizer, gate_weight=gate_weight)
        writes.append(row)
        max_touched = max(max_touched, int(row["n_touched"]))
        untouched_ok = untouched_ok and bool(row["untouched_slots_byte_identical"])
    for _ in range(episode.delay_steps):
        chassis.hard_boundary()
    for event in episode.updates:
        row = write_cpsi_event(chassis, event, optimizer=optimizer, gate_weight=gate_weight)
        writes.append(row)
        max_touched = max(max_touched, int(row["n_touched"]))
        untouched_ok = untouched_ok and bool(row["untouched_slots_byte_identical"])
    for _ in range(episode.delay_after_update):
        chassis.hard_boundary()
    target = probe_episode(chassis, episode)
    unrelated_n = len(episode.unrelated_probes)
    unrelated_acc = 1.0
    if unrelated_n:
        unrelated_ep = PersistenceEpisode(
            bindings=(),
            probes=episode.unrelated_probes,
            delay_steps=0,
            variant=episode.variant,
            n_bindings=episode.n_bindings,
            seed=episode.seed,
            partition=episode.partition,
        )
        unrelated_acc = float(probe_episode(chassis, unrelated_ep)["accuracy"])
    nll_mean = 0.0
    if target["n"]:
        nll_mean = sum(float(p["nll"]) for p in target["probes"]) / float(target["n"])
    return {
        "accuracy": target["accuracy"],
        "n": target["n"],
        "unrelated_accuracy": unrelated_acc,
        "unrelated_n": unrelated_n,
        "nll": nll_mean,
        "writes": writes,
        "n_revisions": sum(int(w["revision"]) for w in writes),
        "max_touched": max_touched,
        "untouched_ok": untouched_ok,
        "cpsi_vs_deterministic_identical": all(
            int(w["revision"]) == int(w["deterministic_overwrite"]) for w in writes
        ),
    }


def _eval_revision_rows(
    chassis: IntegratedChassis, episodes: list[PersistenceEpisode]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool, bool]:
    rows: list[dict[str, Any]] = []
    locality: list[dict[str, Any]] = []
    untouched_ok = True
    max_touched_ok = True
    deterministic_identical = True
    for episode in episodes:
        result = run_cpsi_episode(chassis, episode)
        rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "seed": episode.seed,
                "partition": episode.partition,
                "accuracy": result["accuracy"],
                "n": result["n"],
                "unrelated_accuracy": result["unrelated_accuracy"],
                "unrelated_n": result["unrelated_n"],
                "nll": result["nll"],
                "n_revisions": result["n_revisions"],
                "max_touched": result["max_touched"],
            }
        )
        locality.extend(
            {**w, "variant": episode.variant, "seed": episode.seed} for w in result["writes"]
        )
        untouched_ok = untouched_ok and bool(result["untouched_ok"])
        max_touched_ok = max_touched_ok and int(result["max_touched"]) <= 1
        deterministic_identical = deterministic_identical and bool(
            result["cpsi_vs_deterministic_identical"]
        )
    return rows, locality, untouched_ok and max_touched_ok, deterministic_identical


def rebuild_e01_holdout_pool(tokenizer: Any) -> list[int]:
    from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
        blocked_tokens as e01_blocked_tokens,
    )

    blocked = e01_blocked_tokens(r01_path=r01_holdout_path())
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    geom_pool = e01_sample_pool(
        eligible=eligible,
        seed_hex=e01_seed(E01_GEOM, namespace=E01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=set(),
    )
    used = set(geom_pool)
    train_pool = e01_sample_pool(
        eligible=eligible,
        seed_hex=e01_seed(E01_TRAIN, namespace=E01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(train_pool)
    return e01_sample_pool(
        eligible=eligible,
        seed_hex=e01_seed(E01_GOV, namespace=E01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )


def slot_surgery(
    chassis: IntegratedChassis, episode: PersistenceEpisode
) -> tuple[bool, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    ok = True
    if chassis.state.E is None:
        return True, rows
    original = chassis.state.clone()
    baseline = probe_episode(chassis, episode)
    unrelated_ep = None
    if episode.unrelated_probes:
        unrelated_ep = PersistenceEpisode(
            bindings=(),
            probes=episode.unrelated_probes,
            delay_steps=0,
            variant=episode.variant,
            n_bindings=episode.n_bindings,
            seed=episode.seed,
            partition=episode.partition,
        )
        unrelated_base = probe_episode(chassis, unrelated_ep)
    else:
        unrelated_base = {"accuracy": 1.0, "n": 0}

    donor_e = permute_values(chassis.state.E)
    donor_state = IntegratedMemoryState(E=donor_e, work_package=WORK_PACKAGE)
    chassis.state = donor_state
    wrong = probe_episode(chassis, episode)
    wrong_ok = (
        float(wrong["accuracy"]) < float(baseline["accuracy"]) or float(wrong["accuracy"]) == 0.0
    )
    rows.append({"kind": "whole_e_wrong_donor", "accuracy": wrong["accuracy"], "ok": int(wrong_ok)})
    ok = ok and wrong_ok

    chassis.state = original.clone()
    if episode.probes:
        from pom_resa_full.backbone.read_interfaces import cosine_top1_select

        probe0 = episode.probes[0]
        q0 = chassis.writer.encode_key(chassis.decoder, cue_ids(probe0)).unsqueeze(0)
        _, alpha, occupied = cosine_top1_select(q0, original.E)  # type: ignore[arg-type]
        target_slot = int(alpha[0].argmax().item()) if occupied else 0
        swapped = substitute_slot(original, donor_state, target_slot)
        chassis.state = swapped
        after0 = int(chassis.probe(cue_ids(probe0))[0, -1].argmax().item())
        targeted_changed = after0 != probe0.answer_token
        unrelated_hold = True
        if unrelated_ep is not None:
            chassis.state = swapped
            unrelated_after = probe_episode(chassis, unrelated_ep)
            unrelated_hold = abs(unrelated_after["accuracy"] - unrelated_base["accuracy"]) < 1e-9
        sub_ok = targeted_changed and unrelated_hold
        rows.append(
            {
                "kind": "targeted_revised_slot_donor",
                "target_slot": target_slot,
                "pred0": after0,
                "ok": int(sub_ok),
            }
        )
        ok = ok and sub_ok

    chassis.state = original.clone()
    sham = sham_restore(original, sham_pair_id="c01-sham", intervention_id="sham-c01")
    chassis.state = sham
    sham_probe = probe_episode(chassis, episode)
    sham_ok = abs(sham_probe["accuracy"] - baseline["accuracy"]) < 1e-9
    rows.append({"kind": "sham_revision", "accuracy": sham_probe["accuracy"], "ok": int(sham_ok)})
    ok = ok and sham_ok
    chassis.state = original
    return ok, rows


def run_false_overwrite_checks(
    chassis: IntegratedChassis, pool: list[int]
) -> tuple[bool, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    ok = True
    primary = BindingEvent(cue_token=pool[0], answer_token=pool[len(pool) // 2], role="target")
    similar = BindingEvent(
        cue_token=pool[0] + 1, answer_token=pool[len(pool) // 2] + 64, role="similar_key"
    )
    unrelated = BindingEvent(
        cue_token=pool[3], answer_token=pool[len(pool) // 2 + 3], role="unrelated"
    )
    chassis.reset_episodic()
    first = write_cpsi_event(chassis, primary)
    if first["decision"] != "raw_commit":
        ok = False
    similar_row = write_cpsi_event(chassis, similar)
    similar_false = bool(similar_row["revision"])
    rows.append(
        {
            "kind": "similar_but_distinct_item",
            "revision": similar_row["revision"],
            "key_cosine": similar_row["key_cosine"],
            "false_overwrite": int(similar_false),
            "ok": int(not similar_false),
        }
    )
    ok = ok and (not similar_false)
    chassis.reset_episodic()
    write_cpsi_event(chassis, primary)
    unrelated_row = write_cpsi_event(chassis, unrelated)
    unrelated_false = bool(unrelated_row["revision"])
    rows.append(
        {
            "kind": "unrelated_item",
            "revision": unrelated_row["revision"],
            "key_cosine": unrelated_row["key_cosine"],
            "false_overwrite": int(unrelated_false),
            "ok": int(not unrelated_false),
        }
    )
    ok = ok and (not unrelated_false)
    chassis.reset_episodic()
    write_cpsi_event(chassis, primary)
    revised = BindingEvent(
        cue_token=primary.cue_token, answer_token=unrelated.answer_token, role="revision"
    )
    rev_row = write_cpsi_event(chassis, revised)
    targeted_ok = bool(rev_row["revision"]) and int(rev_row["n_touched"]) == 1
    rows.append(
        {
            "kind": "targeted_revision",
            "revision": rev_row["revision"],
            "key_cosine": rev_row["key_cosine"],
            "ok": int(targeted_ok),
        }
    )
    ok = ok and targeted_ok
    return ok, rows


def provenance_never_read_audit() -> dict[str, Any]:
    forbidden = ("provenance.records", "provenance.as_list", "self.provenance.records")
    sources = {
        "commit": inspect.getsource(LearnedBoundaryConsolidator.commit),
        "write_binding": inspect.getsource(IntegratedChassis.write_binding),
        "commit_write": inspect.getsource(IntegratedChassis.commit_write),
        "probe": inspect.getsource(IntegratedChassis.probe),
        "route": inspect.getsource(IndependentScoreTopKRouter.route),
    }
    reads = {name: any(token in src for token in forbidden) for name, src in sources.items()}
    revise_src = inspect.getsource(LearnedBoundaryConsolidator._revise)
    return {
        "mode": "research_telemetry_only",
        "canonical_trajectory_state": False,
        "read_by_reader": False,
        "read_by_writer": False,
        "read_by_cpsi_decision": reads["commit"],
        "read_by_router": reads["route"],
        "read_by_probe": reads["probe"],
        "read_by_commit_write": reads["commit_write"],
        "read_by_write_binding": reads["write_binding"],
        "revise_appends_only": "self.provenance.append" in revise_src
        and "self.provenance.records" not in revise_src,
        "unit_tests": "tests/test_g01_d01f2_c01.py",
        "preferred": "A_external_research_metadata",
    }


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
    router_path: Path,
    cpsi_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_g01_d01f2_c01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    state = load_state(snapshot)
    if state.E is None:
        raise InvalidConfigError("restore snapshot missing E")
    if native_4096_present(state):
        raise InvalidConfigError("restored E has native 4096-d tensors")
    router = IndependentScoreTopKRouter(
        hidden_dim=CANONICAL_E_DIM, n_slots=cfg.chassis.episodic.n_slots, top_k=1
    )
    router.load_state_dict(torch.load(router_path, map_location="cpu", weights_only=True))
    chassis = build_c01_chassis(cfg, decoder, pca, alt_b, router=router, state=state)
    chassis.freeze_router()
    if isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        chassis.consolidator.load_state_dict(
            torch.load(cpsi_path, map_location="cpu", weights_only=True)
        )
        chassis.freeze_cpsi()
    from pom_resa_full.interventions.restore import SNAPSHOT_INPUT

    input_ids = torch.load(snapshot / SNAPSHOT_INPUT, map_location="cpu", weights_only=True)
    logits = chassis.probe(input_ids)
    unrelated_path = snapshot / "unrelated_input.pt"
    unrelated_pred = None
    if unrelated_path.is_file():
        unrelated_ids = torch.load(unrelated_path, map_location="cpu", weights_only=True)
        unrelated_pred = int(chassis.probe(unrelated_ids)[0, -1].argmax().item())
    carriers = chassis.hidden_carrier_scan()
    result = {
        "pid": os.getpid(),
        "restored_state_hash": hash_state(chassis.state),
        "hidden_carriers": carriers,
        "native_4096_present": native_4096_present(chassis.state),
        "compact_bytes": inherited_compact_bytes(chassis.state),
        "pca_sha256": pca.w_down_sha256(),
        "alt_b_sha256": alt_b.w_down_sha256(),
        "predicted": int(logits[0, -1].argmax().item()),
        "unrelated_predicted": unrelated_pred,
        "received_provenance": False,
        "received_prior_tokens": False,
        "use_cache": False,
    }
    torch.save(logits.detach().cpu(), out_dir_path / "logits.pt")
    write_json(out_dir_path / "worker_result.json", result)
    decoder.assert_still_frozen()
    return result


def run_g01_d01f2_c01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_c01_provenance()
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
    out = out_dir()
    if out.name in {D01F2_DIR_NAME, D01F2_D01_DIR_NAME, R01_DIR_NAME, E01_DIR_NAME}:
        raise InvalidConfigError("refusing to write into a sealed historical directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    generator = freeze_generator_registration()
    training_policy = freeze_training_policy()
    pass_thresholds = freeze_pass_thresholds()
    match_thresholds = freeze_cpsi_match_thresholds()
    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": "qualify Qwen3-8B Cpsi / selective revision portability",
        "does_not_train_fevg": True,
        "does_not_migrate": True,
        "does_not_install_schema_0_3": True,
        "does_not_activate_s": True,
        "does_not_activate_f": True,
        "does_not_activate_p_sep": True,
        "does_not_activate_learned_f07": True,
        "does_not_open_61000": True,
        "does_not_use_62000_63999": True,
        "does_not_freeze_c01_release_candidate": True,
        "does_not_implement_f12": True,
        "does_not_run_memorytrap_training": True,
        "learned_router_utility_earned": False,
        "entry_gate": E01_CLASS_A,
        "e01_evidence_commit": E01_EVIDENCE_COMMIT,
        "e01_report_commit": identity["e01_report_commit"],
        "training_policy": training_policy,
        "pass_thresholds": pass_thresholds,
        "match_thresholds": match_thresholds,
        "generator": generator,
        "allowed_classes": list(ALLOWED_CLASSES),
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
    write_json(
        out / "e01_pin.json",
        {
            "e01_evidence_commit": E01_EVIDENCE_COMMIT,
            "e01_report_commit": identity["e01_report_commit"],
            "primary": E01_CLASS_A,
            "router_sha256": router_digest,
            "router_path": str(e01_router_path()),
            "learned_router_utility_earned": False,
            "key_pca_w_down_sha256": pca.w_down_sha256(),
            "alt_b_w_down_sha256": alt_b.w_down_sha256(),
            "encode_value_scale": SEALED_VALUE_SCALE,
            "address": "cosine_top1_v1",
            "backbone": pin_payload(),
        },
    )
    write_json(out / "cpsi_training_manifest.json", training_policy)

    tokenizer = _qwen3_8b_tokenizer()
    blocked = blocked_tokens(r01_path=r01_holdout_path(), tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    geom_pool = sample_pool(
        eligible=eligible,
        seed_hex=c01_seed(GEOMETRY_DEV_OFFSET, namespace=C01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=set(),
    )
    used = set(geom_pool)
    train_pool = sample_pool(
        eligible=eligible,
        seed_hex=c01_seed(TRAINING_DEV_OFFSET, namespace=C01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(train_pool)
    hold_pool = sample_pool(
        eligible=eligible,
        seed_hex=c01_seed(GOVERNING_SEED_OFFSET, namespace=C01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    geom_bindings = geometry_bindings(geom_pool)
    cfg = load_g01_d01f2_c01_config(config_path())
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("writer value_scale drifted from sealed 50")
    if abs(cfg.consolidator.match_min_cosine - MATCH_MIN_COSINE) > 0:
        raise InvalidConfigError("match_min_cosine drifted from frozen 0.9995")

    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    backbone_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    chassis = build_c01_chassis(cfg, decoder, pca, alt_b)
    load_frozen_e01_router(chassis, e01_router_path())
    unrelated_geom_cue = geom_pool[N_POOL // 3]
    geometry = run_cpsi_match_geometry(chassis, geom_bindings, unrelated_cue=unrelated_geom_cue)
    write_json(out / "match_geometry.json", geometry)
    if geometry["geometry_blocked"]:
        primary = CLASS_B
        _finalize_blocked(
            out,
            primary,
            identity,
            d01f2_snap,
            d01f2_d01_snap,
            r01_snap,
            e01_snap,
            geometry,
            t0,
            persist_ledger,
            backbone_hash,
        )
        return {"summary": {"primary": primary}, "out_dir": str(out), "primary": primary}

    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("C01 requires LearnedBoundaryConsolidator")
    chassis.consolidator.load_state_dict(
        {
            "match_scale": torch.tensor(HISTORICAL_MATCH_SCALE),
            "match_bias": torch.tensor(HISTORICAL_MATCH_BIAS),
            "residual_scale": torch.tensor(HISTORICAL_RESIDUAL_SCALE),
        }
    )
    params = [p for p in chassis.consolidator.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.training.cpsi_lr)
    tbptt = build_tbptt()
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)
    dev_eps = iter_dev_revision_episodes(
        train_pool, episodes_per_load=cfg.training.episodes_per_load, seed=cfg.training.seed
    )
    hold_eps = iter_holdout_revision_episodes(hold_pool)
    curves: list[dict[str, Any]] = []
    for ep_i, episode in enumerate(dev_eps):
        result = run_cpsi_episode(
            chassis,
            episode,
            optimizer=optimizer,
            gate_weight=cfg.training.gate_aux_weight,
        )
        curves.append(
            {
                "episode": ep_i,
                "partition": "dev",
                "variant": episode.variant,
                "n_bindings": episode.n_bindings,
                "accuracy": result["accuracy"],
                "unrelated_accuracy": result["unrelated_accuracy"],
                "nll": result["nll"],
                "n_revisions": result["n_revisions"],
                "tbptt_horizon": tbptt.horizon,
            }
        )
    training_policy_out = dict(training_policy)
    training_policy_out["development_episodes"] = curves
    write_json(out / "cpsi_training_manifest.json", training_policy_out)
    chassis.freeze_cpsi()
    cpsi_path = out / "cpsi_static.pt"
    torch.save(chassis.consolidator.state_dict(), cpsi_path)
    cpsi_sha = sha256_file(cpsi_path)
    cpsi_weights = {
        name: float(tensor.detach().cpu().item())
        for name, tensor in chassis.consolidator.state_dict().items()
    }

    revision_rows, locality_rows, locality_ok, deterministic_identical = _eval_revision_rows(
        chassis, hold_eps
    )
    saved_cpsi = chassis.consolidator.state_dict()
    chassis.lesion_cpsi_to_raw_commit()
    lesion_rows, _, _, _ = _eval_revision_rows(chassis, hold_eps)
    restored = LearnedBoundaryConsolidator(
        match_scale=cfg.consolidator.match_scale,
        match_bias=cfg.consolidator.match_bias,
        residual_scale=cfg.consolidator.residual_scale,
        gate_threshold=cfg.consolidator.gate_threshold,
        match_min_cosine=cfg.consolidator.match_min_cosine,
        allow_global_rewrite=cfg.consolidator.allow_global_rewrite,
        research_provenance=cfg.consolidator.research_provenance,
        max_touched=cfg.consolidator.max_touched,
    )
    restored.load_state_dict(saved_cpsi)
    chassis.consolidator = restored
    chassis.freeze_cpsi()

    raw_chassis = build_c01_chassis(cfg, decoder, pca, alt_b, enable_cpsi=False)
    load_frozen_e01_router(raw_chassis, e01_router_path())
    if not isinstance(raw_chassis.consolidator, FixedRawCommit):
        raise InvalidConfigError("raw-commit baseline must use FixedRawCommit")
    raw_rows, _, _, _ = _eval_revision_rows(raw_chassis, hold_eps)

    metric_variants = cfg.thresholds.revision_metric_variants
    metric_cpsi = _filter_metric_rows(revision_rows, metric_variants)
    metric_lesion = _filter_metric_rows(lesion_rows, metric_variants)
    metric_raw = _filter_metric_rows(raw_rows, metric_variants)
    cpsi_acc = _weighted_mean(metric_cpsi, "accuracy")
    lesion_acc = _weighted_mean(metric_lesion, "accuracy")
    raw_acc = _weighted_mean(metric_raw, "accuracy")
    exception_cpsi = _weighted_mean(_filter_metric_rows(revision_rows, ("exception",)), "accuracy")
    exception_raw = _weighted_mean(_filter_metric_rows(raw_rows, ("exception",)), "accuracy")
    lift = cpsi_acc - raw_acc
    lesion_drop = cpsi_acc - lesion_acc
    exception_ok = exception_cpsi >= exception_raw - cfg.thresholds.unrelated_max_drop
    revision_gate_ok = (
        cpsi_acc >= cfg.thresholds.revision_min_accuracy
        and lift >= cfg.thresholds.revision_min_lift_vs_raw
        and lesion_drop >= cfg.thresholds.lesion_min_drop
        and exception_ok
    )
    learned_cpsi_parameter_utility = "NOT_EARNED" if deterministic_identical else "DESCRIPTIVE_ONLY"

    e01_hold_pool = rebuild_e01_holdout_pool(tokenizer)
    e01_hold_eps = e01_iter_holdout(e01_hold_pool)
    basic_rows: list[dict[str, Any]] = []
    similar_rows: list[dict[str, Any]] = []
    for episode in e01_hold_eps:
        if episode.variant == "plain" and episode.n_bindings in BASIC_E_LOADS:
            run_episode_writes(
                chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
            )
            probed = probe_episode(chassis, episode)
            basic_rows.append(
                {
                    "n_bindings": episode.n_bindings,
                    "variant": episode.variant,
                    "accuracy": probed["accuracy"],
                    "n": probed["n"],
                    "source": "e01_engineering_holdout_regression_only",
                }
            )
        if episode.variant == "similar_key" and episode.n_bindings == 8:
            run_episode_writes(
                chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
            )
            probed = probe_episode(chassis, episode)
            similar_rows.append(
                {
                    "n_bindings": episode.n_bindings,
                    "variant": episode.variant,
                    "accuracy": probed["accuracy"],
                    "n": probed["n"],
                    "prior_floor": E01_SIMILAR_KEY_N8_FLOOR,
                    "frozen_min": SIMILAR_KEY_N8_MIN,
                    "source": "e01_engineering_holdout_regression_only",
                }
            )
    basic_acc = _weighted_mean(basic_rows, "accuracy") if basic_rows else 0.0
    similar_acc = _weighted_mean(similar_rows, "accuracy") if similar_rows else 0.0
    basic_e_ok = basic_acc >= BASIC_E_MIN and similar_acc >= SIMILAR_KEY_N8_MIN

    r01_bindings = load_r01_holdout_bindings(path=r01_holdout_path())
    from pom_resa_full.config import load_phase_e_config
    from pom_resa_full.g01_d01f2_e01 import config_path as e01_config_path

    e01_cfg = load_phase_e_config(e01_config_path())
    canary = oracle_canary(chassis, pca, alt_b, e01_cfg, r01_bindings)
    write_json(out / "oracle_reader_regression.json", canary)
    if not canary.get("selective_pass"):
        basic_e_ok = False

    qualifying = next(
        (ep for ep in hold_eps if ep.variant == "revision" and ep.n_bindings == 1),
        hold_eps[0] if hold_eps else None,
    )
    intervention_ok = True
    intervention_rows: list[dict[str, Any]] = []
    false_ok, false_rows = run_false_overwrite_checks(chassis, hold_pool)
    intervention_rows.extend(false_rows)
    intervention_ok = intervention_ok and false_ok
    qualifying_state: IntegratedMemoryState | None = None
    if qualifying is not None:
        run_cpsi_episode(chassis, qualifying)
        surgery_ok, surgery_rows = slot_surgery(chassis, qualifying)
        intervention_rows.extend(surgery_rows)
        intervention_ok = intervention_ok and surgery_ok
        qualifying_state = chassis.state.clone()

    nonlocal_writes = (not locality_ok) or (not intervention_ok)
    compact_live = inherited_compact_bytes(chassis.state)
    native = native_4096_present(chassis.state)
    compact_ok = compact_live <= HARD_CEILING_BYTES and not native

    restore: dict[str, Any] = {"ran": False}
    hidden_carrier = bool(chassis.hidden_carrier_scan())
    restore_ok = False
    if qualifying is not None and qualifying_state is not None:
        chassis.state = qualifying_state
        revised_probe = qualifying.probes[0]
        unrelated_probe = (
            qualifying.unrelated_probes[0]
            if qualifying.unrelated_probes
            else BindingEvent(cue_token=1, answer_token=2)
        )
        cue = cue_ids(revised_probe)
        unrelated_cue = cue_ids(unrelated_probe)
        parent_logits = chassis.probe(cue)
        parent_unrelated = int(chassis.probe(unrelated_cue)[0, -1].argmax().item())
        snap = out / "restore" / "snapshot"
        write_restore_snapshot(
            snap, state=chassis.state, input_ids=cue, logits=parent_logits, backbone_state=None
        )
        torch.save(unrelated_cue.detach().cpu(), snap / "unrelated_input.pt")
        parent_hash = hash_state(chassis.state)
        parent_pid = os.getpid()
        parent_pred = int(parent_logits[0, -1].argmax().item())
        decoder.module.to("cpu")
        del decoder
        _free_cuda()
        worker_out = out / "restore" / "worker"
        _spawn(
            [
                sys.executable,
                "-m",
                "pom_resa_full",
                "g01-d01f2-c01-restore-worker",
                "--snapshot",
                str(snap),
                "--alt-b",
                str(alt_b_path),
                "--pca",
                str(pca_path),
                "--router",
                str(e01_router_path()),
                "--cpsi",
                str(cpsi_path),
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
        behavior_ok = int(worker.get("predicted", -1)) == parent_pred
        unrelated_ok = int(worker.get("unrelated_predicted", -2)) == parent_unrelated
        revised_persists = parent_pred == revised_probe.answer_token and behavior_ok
        unrelated_persists = parent_unrelated == unrelated_probe.answer_token and unrelated_ok
        logits_ok = float(logit_cmp["max_abs"]) <= cfg.thresholds.restore_logits_max_abs
        no_carriers = list(worker["hidden_carriers"]) == []
        restore_ok = bool(
            hash_ok
            and behavior_ok
            and unrelated_ok
            and revised_persists
            and unrelated_persists
            and logits_ok
            and no_carriers
            and int(worker["pid"]) != parent_pid
            and not worker.get("native_4096_present")
            and not worker.get("received_provenance")
        )
        hidden_carrier = hidden_carrier or (not no_carriers)
        restore = {
            "ran": True,
            "ok": restore_ok,
            "parent_pid": parent_pid,
            "worker_pid": worker["pid"],
            "parent_hash": parent_hash,
            "worker_hash": worker["restored_state_hash"],
            "parent_pred": parent_pred,
            "worker_pred": worker.get("predicted"),
            "parent_unrelated_pred": parent_unrelated,
            "worker_unrelated_pred": worker.get("unrelated_predicted"),
            "revised_answer_persists": revised_persists,
            "unrelated_answer_persists": unrelated_persists,
            "logits_max_abs": logit_cmp["max_abs"],
            "hidden_carriers_worker": worker["hidden_carriers"],
            "native_4096_present": worker["native_4096_present"],
            "received_provenance": worker.get("received_provenance"),
        }
        decoder = build_qwen3_8b(cfg.chassis.backbone)
        chassis = build_c01_chassis(cfg, decoder, pca, alt_b)
        load_frozen_e01_router(chassis, e01_router_path())
        if isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
            chassis.consolidator.load_state_dict(saved_cpsi)
            chassis.freeze_cpsi()
        chassis.state = qualifying_state

    after_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    if after_hash != backbone_hash:
        hidden_carrier = True
    decoder.assert_still_frozen()

    census = census_state(
        chassis.state,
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
        s_dim=0,
        kv_dtype=torch.bfloat16,
        context_dim=0,
    )
    compact_audit = {
        "inherited_logical_bytes": compact_live,
        "prospective_e_only_bytes": prospective["E_total"],
        "prospective_total_no_s": prospective["total_logical_bytes"],
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "compact_ok": compact_ok,
        "kv_dtype": "bfloat16",
        "occupancy_dtype": "float32",
        "strength_dtype": "float32",
        "slot_status_dtype": "int32",
        "cpsi_weights_are_static_parameters": True,
        "s_off": True,
        "f_off": True,
        "r_state": 0,
        "native_4096_present": native,
        "recomputed_from_actual_tensors": True,
        "no_hidden_float32_e_mirror": True,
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
            "provenance_not_canonical": True,
        },
    )
    write_json(out / "restore_replay.json", restore)
    provenance_audit = provenance_never_read_audit()
    provenance_audit["n_appended_during_cpsi_eval"] = sum(
        int(r.get("provenance_appended", 0)) for r in locality_rows
    )
    provenance_audit["restore_snapshot_contains_provenance"] = False
    write_json(out / "provenance_audit.json", provenance_audit)
    _write_csv(out / "revision_results.csv", revision_rows)
    _write_csv(out / "cpsi_lesion.csv", lesion_rows)
    _write_csv(out / "raw_commit_baseline.csv", raw_rows)
    _write_csv(out / "exception_results.csv", _filter_metric_rows(revision_rows, ("exception",)))
    _write_csv(out / "locality_results.csv", locality_rows)
    _write_csv(out / "basic_e_regression.csv", basic_rows)
    _write_csv(out / "similar_key_regression.csv", similar_rows)
    _write_csv(out / "slot_interventions.csv", intervention_rows)

    primary = classify_c01(
        hidden_carrier=hidden_carrier,
        native_4096=native,
        compact_ok=compact_ok,
        geometry_blocked=False,
        restore_ok=bool(restore.get("ok")),
        nonlocal_writes=nonlocal_writes,
        basic_e_ok=basic_e_ok,
        revision_gate_ok=revision_gate_ok,
    )
    a_requirements = {
        "e01_compact_writer_functional": basic_acc >= BASIC_E_MIN,
        "r01_reader_canary_selective_pass": bool(canary.get("selective_pass")),
        "fixed_0_9995_interpretable": bool(geometry.get("interpretable_cpsi_test")),
        "revision_update_gate": revision_gate_ok,
        "same_checkpoint_lesion_causal": lesion_drop >= cfg.thresholds.lesion_min_drop,
        "raw_baseline_weaker": lift >= cfg.thresholds.revision_min_lift_vs_raw,
        "exception_non_degraded": exception_ok,
        "basic_e_within_tolerance": basic_acc >= BASIC_E_MIN,
        "similar_key_acceptable": similar_acc >= SIMILAR_KEY_N8_MIN,
        "max_touched_le_1": locality_ok,
        "unrelated_slots_byte_identical": locality_ok,
        "targeted_slot_interventions_local": intervention_ok,
        "fresh_process_compact_restore": bool(restore.get("ok")),
        "compact_le_262144": compact_ok,
        "provenance_not_hidden_carrier": not provenance_audit["read_by_cpsi_decision"],
        "backbone_hash_unchanged": after_hash == backbone_hash,
    }
    if primary == CLASS_A and not all(a_requirements.values()):
        primary = CLASS_C
    scientific = {
        "primary": primary,
        "allowed_classes": list(ALLOWED_CLASSES),
        "a_requirements": a_requirements,
        "revision_accuracy": cpsi_acc,
        "raw_commit_accuracy": raw_acc,
        "lesion_accuracy": lesion_acc,
        "revision_lift_vs_raw": lift,
        "lesion_drop": lesion_drop,
        "exception_accuracy": exception_cpsi,
        "exception_raw_accuracy": exception_raw,
        "basic_e_accuracy": basic_acc,
        "similar_key_n8_accuracy": similar_acc,
        "learned_cpsi_parameter_utility": learned_cpsi_parameter_utility,
        "learned_router_utility_earned": False,
        "cpsi_weights": cpsi_weights,
        "canary": canary.get("classification"),
        "geometry_blocked": False,
        "restore_ok": restore.get("ok"),
        "compact_bytes": compact_live,
        "opened_61000": False,
        "trained_fevg": False,
        "migrated": False,
        "schema_0_3_installed": False,
        "p_sep": False,
        "s_activated": False,
        "e01_report_commit": identity["e01_report_commit"],
        "e01_evidence_commit": E01_EVIDENCE_COMMIT,
        "does_not_claim_semantic_abstraction": True,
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
        "failed_run_compute_hours": 0.0,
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
        "revision_accuracy": cpsi_acc,
        "raw_commit_accuracy": raw_acc,
        "lesion_accuracy": lesion_acc,
        "learned_cpsi_parameter_utility": learned_cpsi_parameter_utility,
        "learned_router_utility_earned": False,
        "compact_bytes": compact_live,
        "restore_ok": restore.get("ok"),
        "canary": canary.get("classification"),
        "e01_report_commit": identity["e01_report_commit"],
        "opened_61000": False,
        "trained_fevg": False,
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
            **file_record(cpsi_path, git_tracked=False),
            "role": "static_cpsi_checkpoint",
            "sha256": cpsi_sha,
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
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=("G01-D01F2-C01 local Qwen3-8B Cpsi portability; USD not estimated"),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "primary": primary}


def _finalize_blocked(
    out: Path,
    primary: str,
    identity: dict[str, str],
    d01f2_snap: dict[str, Any],
    d01f2_d01_snap: dict[str, Any],
    r01_snap: dict[str, Any],
    e01_snap: dict[str, Any],
    geometry: dict[str, Any],
    t0: float,
    persist_ledger: bool,
    backbone_hash: str,
) -> None:
    empty_csvs = (
        "revision_results.csv",
        "cpsi_lesion.csv",
        "raw_commit_baseline.csv",
        "exception_results.csv",
        "locality_results.csv",
        "basic_e_regression.csv",
        "similar_key_regression.csv",
        "slot_interventions.csv",
    )
    for name in empty_csvs:
        _write_csv(out / name, [])
    for name, payload in (
        ("provenance_audit.json", {"skipped": True, "reason": CLASS_B}),
        ("restore_replay.json", {"ran": False, "reason": CLASS_B}),
        ("oracle_reader_regression.json", {"skipped": True, "reason": CLASS_B}),
        ("compact_boundary_audit.json", {"skipped": True, "reason": CLASS_B}),
        ("state_census.json", {"skipped": True}),
        (
            "hidden_carrier_audit.json",
            {"hidden_carrier_found": False, "backbone_hash": backbone_hash},
        ),
    ):
        write_json(out / name, payload)
    scientific = {
        "primary": primary,
        "geometry_blocked": True,
        "geometry": geometry,
        "e01_report_commit": identity["e01_report_commit"],
    }
    write_json(out / "scientific_classification.json", scientific)
    write_json(out / "next_stage_readiness.json", next_stage_for(primary))
    wall = time.perf_counter() - t0
    write_json(
        out / "resource_snapshot.json",
        {
            "accelerator_hours": wall / 3600.0,
            "wall_time_s": wall,
            "peak_vram_bytes": _peak_alloc_bytes(),
            "charged_usd_not_estimated": True,
            "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
            "prior_8_12_reconciliation_already_recorded": True,
        },
    )
    write_json(out / "summary.json", {"primary": primary, "work_package": WORK_PACKAGE})
    records = [
        file_record(out / name, git_tracked=True)
        for name in REQUIRED_ARTIFACTS
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package=WORK_PACKAGE, status=primary)
    verify_sealed(d01f2_snap, D01F2_REQUIRED_ARTIFACTS, g01_d01f2_dir())
    verify_sealed(
        d01f2_d01_snap,
        D01F2_D01_REQUIRED_ARTIFACTS,
        artifacts_dir() / D01F2_D01_DIR_NAME,
    )
    verify_sealed(r01_snap, R01_REQUIRED_ARTIFACTS, r01_dir())
    verify_sealed(e01_snap, E01_REQUIRED_ARTIFACTS, e01_dir())
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description="G01-D01F2-C01 blocked at Cpsi match geometry; USD not estimated",
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=_peak_alloc_bytes(),
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
                failed_run=True,
            )
        )


def main() -> int:
    payload = run_g01_d01f2_c01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
