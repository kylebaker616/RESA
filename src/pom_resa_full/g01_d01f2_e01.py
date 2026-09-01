"""G01-D01F2-E01: Qwen3-8B episodic writer portability qualification.

Ports the historical F03 writer onto the frozen R01 8B reader. Does not
train FEVG, migrate canonical RESA, activate Cpsi/S/F/P_sep, install
schema 0.3, open 61000, or implement F12.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.projected_reader import (
    DualProjectedGatedResidualInterface,
    DualProjectedMatchedKVWriter,
    build_dual_projected_oracle_episodic,
)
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
from pom_resa_full.config import ChassisConfig, PhaseEConfig, load_phase_e_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.deployed_key_geometry import (
    freeze_geometry_thresholds,
    run_deployed_key_geometry,
)
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    erase_bank,
    isolate_occupied_slot,
    oracle_state_from_e,
    permute_values,
    random_same_shape,
)
from pom_resa_full.eval.oracle_reader import (
    SELECTIVE_PASS,
    _accuracy,
    classify_interface,
    probe_binding,
)
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    E01_DEV_NAMESPACE,
    E01_HOLDOUT_NAMESPACE,
    GEOMETRY_DEV_OFFSET,
    GOVERNING_SEED_OFFSET,
    LOADS,
    N_POOL,
    TRAINING_DEV_OFFSET,
    VARIANT_SEED_OFFSET,
    VARIANTS,
    blocked_tokens,
    e01_seed,
    freeze_generator_registration,
    geometry_bindings,
    iter_dev_episodes,
    iter_holdout_episodes,
    sample_pool,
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
from pom_resa_full.interventions.runtime import RuntimeOverrides
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, substitute_slot
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.memory.sparse_router import (
    FirstEmptyRouter,
    IndependentScoreTopKRouter,
    routing_entropy,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state, logical_bytes
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState, empty_episodic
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
from pom_resa_full.training.objectives import occupancy_churn, probe_nll, router_entropy_loss
from pom_resa_full.training.tbptt import build_tbptt

WORK_PACKAGE = "G01-D01F2-E01"
DIR_NAME = "G01_D01F2_E01_8B_E_Writer"
R01_EVIDENCE_COMMIT = "8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90"
R01_REPORT_SUBJECT = "docs(G01-D01F2-R01): record 8B projection repair qualification"
EXPECTED_PCA_W_DOWN = "b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342"
EXPECTED_ALT_B_W_DOWN = "325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a"
SEALED_VALUE_SCALE = 50.0
F03_WRITER_MIN_ACCURACY = 0.75
F03_CONTROL_MAX_ACCURACY = 0.375
VARIANT_MIN_ACCURACY = 0.75
DIRECTEOPT_USEFUL = 0.75

CLASS_A = "8B_E_WRITER_PORTABILITY_PASS"
CLASS_B = "8B_E_KEY_GEOMETRY_BLOCKED"
CLASS_C = "8B_E_FORWARD_WRITER_OPTIMIZATION_FAILURE_DIRECTEOPT_PASS"
CLASS_D = "8B_E_STATE_EXISTENCE_OR_CAPACITY_FAILURE_DIRECTEOPT_FAIL"
CLASS_E = "8B_E_INTERFERENCE_OR_CAPACITY_FAILURE"
CLASS_F = "8B_E_NONSELECTIVE_OR_NONLOCAL_WRITES"
CLASS_G = "8B_E_COMPACT_RESTORE_FAILURE"
CLASS_H = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "reader_pin.json",
    "writer_training_manifest.json",
    "deployed_key_geometry.json",
    "development_training_curves.json",
    "holdout_manifest.json",
    "heldout_binding.csv",
    "load_ladder.csv",
    "interference_per_write.csv",
    "routing_diagnostics.json",
    "comparator_summary.md",
    "slot_interventions.csv",
    "compact_boundary_audit.json",
    "restore_replay.json",
    "oracle_reader_regression.json",
    "optional_direct_eopt.json",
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
    return repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_e01.yaml"


def r01_dir() -> Path:
    return artifacts_dir() / R01_DIR_NAME


def r01_holdout_path() -> Path:
    return (
        repo_root()
        / "data"
        / "resa_full"
        / "engineering_holdout"
        / "g01_d01f2_r01_oracle_bindings.json"
    )


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_r01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{R01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == R01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != R01_EVIDENCE_COMMIT:
                raise InvalidConfigError("R01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("R01 report commit not found above the evidence parent")


def assert_e01_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != FEASIBILITY_BRANCH:
        raise InvalidConfigError(f"expected {FEASIBILITY_BRANCH}, found {branch}")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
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
        "scheduler": "none",
        "max_steps": "one_pass_registered_dev_episodes",
        "batch": 1,
        "microbatch": 1,
        "training_seed": 0,
        "episodes_per_load": 2,
        "curriculum_loads": list(LOADS),
        "curriculum_variants_cycle": list(VARIANTS),
        "checkpoint_selection_rule": "last_registered_training_step",
        "early_stop_rule": "none",
        "tbptt_horizon": tbptt.horizon,
        "detach_sites": list(tbptt.detach_sites),
        "auxiliary_router_entropy_weight": 0.05,
        "load_distribution": "equal_episodes_per_load",
        "comparator_exposure": "holdout_only_not_used_for_checkpoint_selection",
        "trainable": "IndependentScoreTopKRouter.Linear(1024, 32) only",
        "frozen": ["backbone", "reader", "key_pca", "alt_b"],
        "does_not_train_against_future_probe_identity": True,
        "teacher_information_firewall": True,
        "historical_f03_policy": True,
        "eight_b_deviations": [
            "router_input_is_frozen_pca_1024_not_raw_4096_hidden",
            "encode_value_is_frozen_alt_b_1024_not_native_unembed",
            "inherited_E_kv_is_bfloat16_at_persistence_boundary",
            "eligible_round_trip_token_pools_replace_sequential_1000_3000",
            "new_engineering_holdout_namespace_65000",
        ],
    }


def freeze_pass_thresholds() -> dict[str, Any]:
    return {
        "frozen_before_holdout_inspection": True,
        "historical_f03_writer_min_accuracy": F03_WRITER_MIN_ACCURACY,
        "historical_f03_writer_must_exceed_null": True,
        "historical_f03_control_max_accuracy": F03_CONTROL_MAX_ACCURACY,
        "historical_f03_oracle_o2_min_diagonal_accuracy": 1.0,
        "variant_min_accuracy": VARIANT_MIN_ACCURACY,
        "variant_threshold_replacement_reason": (
            "Historical F03 holdout episodes were plain-only, so distractor/"
            "partial-cue/delay/similar-key had no separate numerical gate. "
            "The F03 writer_min_accuracy=0.75 and must-exceed-null rule is "
            "applied to those registered conditions before holdout scores."
        ),
        "learned_router_need_not_beat_first_empty": True,
        "directeopt_useful_accuracy": DIRECTEOPT_USEFUL,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
    }


def classify_e01(
    *,
    hidden_carrier: bool,
    native_4096: bool,
    geometry_blocked: bool,
    restore_ok: bool | None,
    nonlocal_writes: bool,
    writer_plain_pass: bool | None,
    interference_pass: bool | None,
    canary_ok: bool | None,
    compact_ok: bool,
    directeopt_ran: bool,
    directeopt_pass: bool | None,
) -> str:
    if hidden_carrier or native_4096 or not compact_ok:
        return CLASS_H
    if geometry_blocked:
        return CLASS_B
    if restore_ok is False:
        return CLASS_G
    if nonlocal_writes:
        return CLASS_F
    if writer_plain_pass is False:
        if directeopt_ran and directeopt_pass is True:
            return CLASS_C
        if directeopt_ran and directeopt_pass is False:
            return CLASS_D
        return CLASS_E
    if interference_pass is False:
        return CLASS_E
    if canary_ok is False:
        return CLASS_F
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    return {
        "primary": primary,
        "authorizes_cpsi_portability": primary == CLASS_A,
        "authorizes_fevg_training": False,
        "authorizes_canonical_migration": False,
        "authorizes_schema_0_3": False,
        "authorizes_f12": False,
        "next_dependency_if_pass": "Cpsi/revision portability, not full-system training",
        "return_for_external_review": primary == CLASS_A,
    }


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


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _spawn(args: list[str]) -> None:
    proc = subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root()),
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{args} failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")


def _peak_alloc_bytes() -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def inherited_compact_bytes(state: IntegratedMemoryState) -> int:
    if state.E is None:
        return 0
    return int(sum(logical_bytes(tensor) for tensor in state.E.tensor_map().values()))


def native_4096_present(state: IntegratedMemoryState) -> bool:
    if state.E is None:
        return False
    return int(state.E.keys.shape[-1]) != CANONICAL_E_DIM or int(state.E.values.shape[-1]) != (
        CANONICAL_E_DIM
    )


def _reader_spec(config: ChassisConfig) -> Any:
    return replace(
        config.reader,
        interface="gated_residual",
        address_mode="cosine_top1_v1",
        injection_layer=-1,
        gating="fixed_one",
        gate=1.0,
    )


def build_e01_chassis(
    cfg: PhaseEConfig,
    decoder: Any,
    pca: Any,
    alt_b: Any,
    *,
    router: IndependentScoreTopKRouter | FirstEmptyRouter | None = None,
    state: IntegratedMemoryState | None = None,
) -> IntegratedChassis:
    spec = _reader_spec(cfg.chassis)
    interface = DualProjectedGatedResidualInterface(spec, pca, alt_b)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        state=state,
        memory_interface=interface,
        writer_spec=cfg.writer,
        router=router,
    )
    chassis.writer = DualProjectedMatchedKVWriter(
        value_scale=cfg.writer.value_scale,
        key_projection=pca,
        value_projection=alt_b,
    )
    if not isinstance(chassis.router, (IndependentScoreTopKRouter, FirstEmptyRouter)):
        chassis.router = IndependentScoreTopKRouter(
            hidden_dim=CANONICAL_E_DIM,
            n_slots=cfg.chassis.episodic.n_slots,
            top_k=cfg.writer.top_k,
        )
    return chassis


def _eligible_mask(occupancy: torch.Tensor) -> list[int]:
    return [int(i) for i, occ in enumerate(occupancy.tolist()) if float(occ) <= 0.0]


def _occupied_mask(occupancy: torch.Tensor) -> list[int]:
    return [int(i) for i, occ in enumerate(occupancy.tolist()) if float(occ) > 0.0]


def run_episode_writes(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    *,
    train_router: bool,
    optimizer: torch.optim.Optimizer | None,
    entropy_weight: float,
) -> list[dict[str, Any]]:
    chassis.reset_episodic()
    rows: list[dict[str, Any]] = []
    assert chassis.state.E is not None
    for wi, event in enumerate(episode.bindings):
        before = chassis.state.E.clone()
        before_hash = hash_state(chassis.state)
        cue = cue_ids(event)
        key = chassis.writer.encode_key(chassis.decoder, cue)
        value = chassis.writer.encode_value(chassis.decoder, event.answer_token)
        entropy_loss_val = 0.0
        raw_scores: list[float] = []
        masked_scores: list[float] = []
        selected_score = 0.0
        entropy = 0.0
        eligible = _eligible_mask(before.occupancy)
        occupied = _occupied_mask(before.occupancy)
        if isinstance(chassis.router, IndependentScoreTopKRouter):
            raw, masked = chassis.router.score_slots(key, chassis.state.E)
            raw_scores = [float(x) for x in raw.detach().cpu().tolist()]
            masked_scores = [float(x) for x in masked.detach().cpu().tolist()]
            entropy = routing_entropy(masked, chassis.state.E.occupancy)
            if train_router:
                loss = entropy_weight * router_entropy_loss(masked, chassis.state.E.occupancy)
                if optimizer is not None and float(loss.detach().item()) != 0.0:
                    optimizer.zero_grad()
                    loss.backward()  # type: ignore[no-untyped-call]
                    optimizer.step()
                entropy_loss_val = float(loss.detach().item())
        inter_before = chassis._interference(key)
        out = chassis.write_binding(cue, event.answer_token)
        assert chassis.state.E is not None
        if int(key.shape[-1]) != CANONICAL_E_DIM or int(value.shape[-1]) != CANONICAL_E_DIM:
            raise InvalidConfigError("writer emitted native-width K/V")
        selected = list(out.trace.write.selected_slots)
        if selected and masked_scores:
            selected_score = float(masked_scores[selected[0]])
        assert_untouched_slots(before, chassis.state.E, touched=set(selected))
        churn = occupancy_churn(before, chassis.state.E)
        inter_after = chassis._interference(key)
        compact = inherited_compact_bytes(chassis.state)
        after_hash = hash_state(chassis.state)
        rows.append(
            {
                "partition": episode.partition,
                "variant": episode.variant,
                "n_bindings": episode.n_bindings,
                "seed": episode.seed,
                "write_index": wi,
                "role": event.role,
                "cue_token": event.cue_token,
                "answer_token": event.answer_token,
                "e_before_hash": before_hash,
                "e_after_hash": after_hash,
                "selected_slot": selected[0] if selected else -1,
                "occupied_mask": json.dumps(occupied),
                "eligible_mask": json.dumps(eligible),
                "key_norm": float(torch.linalg.vector_norm(key.float()).item()),
                "value_norm": float(torch.linalg.vector_norm(value.float()).item()),
                "router_scores": json.dumps(raw_scores),
                "masked_scores": json.dumps(masked_scores),
                "selected_score": selected_score,
                "routing_entropy": entropy,
                "slot_occupancy_after": int((chassis.state.E.occupancy > 0).sum().item()),
                "slot_churn_new": churn["newly_occupied"],
                "touched_slots": json.dumps(selected),
                "untouched_slot_checksum": out.trace.write.untouched_slot_checksum,
                "interference_before": inter_before["max_cosine_occupied"],
                "interference_after": inter_after["max_cosine_occupied"],
                "compact_state_bytes": compact,
                "key_dim": int(chassis.state.E.keys.shape[-1]),
                "value_dim": int(chassis.state.E.values.shape[-1]),
                "kv_dtype": str(chassis.state.E.keys.dtype).replace("torch.", ""),
                "router_entropy_loss": entropy_loss_val,
                "sanitation": out.sanitation.ok,
            }
        )
        chassis.hard_boundary()
    for _ in range(episode.delay_steps):
        chassis.hard_boundary()
    return rows


def probe_episode(chassis: IntegratedChassis, episode: PersistenceEpisode) -> dict[str, Any]:
    correct = 0
    rows: list[dict[str, Any]] = []
    for event in episode.probes:
        logits = chassis.probe(cue_ids(event))
        pred = int(logits[0, -1].argmax().item())
        ok = pred == event.answer_token
        correct += int(ok)
        rows.append(
            {
                "cue_token": event.cue_token,
                "answer_token": event.answer_token,
                "predicted": pred,
                "correct": ok,
                "nll": float(probe_nll(logits, event.answer_token).item()),
            }
        )
    n = len(episode.probes)
    return {
        "accuracy": correct / float(n) if n else 0.0,
        "n": n,
        "correct": correct,
        "probes": rows,
    }


def _full_context_ceiling(decoder: Any, episode: PersistenceEpisode) -> dict[str, Any]:
    tokens: list[int] = []
    for event in episode.bindings:
        tokens.extend([event.cue_token] * event.cue_repeat)
        tokens.append(event.answer_token)
    correct = 0
    for event in episode.probes:
        seq = tokens + [event.cue_token]
        ids = torch.tensor([seq], dtype=torch.long)
        logits = decoder.forward(ids).logits
        pred = int(logits[0, -1].argmax().item())
        correct += int(pred == event.answer_token)
    n = len(episode.probes)
    return {"accuracy": correct / float(n) if n else 0.0, "n": n}


def _eval_bank(
    chassis: IntegratedChassis, episode: PersistenceEpisode, bank_fn: Any
) -> dict[str, Any]:
    assert chassis.state.E is not None
    chassis.state = IntegratedMemoryState(
        E=bank_fn(chassis.state.E.clone()), work_package=WORK_PACKAGE
    )
    return probe_episode(chassis, episode)


def run_direct_eopt_dual(
    chassis: IntegratedChassis,
    pca: Any,
    alt_b: Any,
    targets: tuple[BindingEvent, ...],
    *,
    steps: int,
    lr: float,
) -> dict[str, Any]:
    decoder = chassis.decoder
    n = len(targets)
    n_slots = int(chassis.config.episodic.n_slots)
    keys = torch.zeros(n_slots, CANONICAL_E_DIM)
    occupancy = torch.zeros(n_slots)
    strength = torch.zeros(n_slots)
    answers: list[int] = []
    cues: list[torch.Tensor] = []
    for i, event in enumerate(targets[:n_slots]):
        cue = cue_ids(event)
        keys[i] = pca.project_down(decoder.forward(cue).hidden[0, -1].detach().cpu())
        occupancy[i] = 1.0
        strength[i] = 1.0
        answers.append(event.answer_token)
        cues.append(cue)
    device = torch.device(decoder.device)
    param = torch.nn.Parameter(torch.zeros(n_slots, CANONICAL_E_DIM, device=device))
    opt = torch.optim.Adam([param], lr=lr)
    losses: list[float] = []
    gate = float(chassis.config.reader.gate)
    for _ in range(steps):
        opt.zero_grad()
        loss = param.sum() * 0.0
        for i, cue in enumerate(cues):
            hidden = decoder.forward(cue).hidden
            last = hidden[0, -1]
            query = pca.project_down(last.detach())
            k_hat = torch.nn.functional.normalize(keys[:n].to(device).float(), dim=-1)
            q_hat = torch.nn.functional.normalize(query.float().to(device), dim=-1)
            slot = int((k_hat @ q_hat).argmax().item())
            retrieved_e = param[slot]
            retrieved_h = alt_b.project_up(retrieved_e)
            injected = last.float() + gate * retrieved_h.float().to(device=last.device)
            logits = decoder.decode_logits(
                injected.unsqueeze(0).unsqueeze(0).to(dtype=decoder.dtype),
                allow_grad=True,
            )
            loss = loss + probe_nll(logits, answers[i])
        if n:
            loss = loss / float(n)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(loss.detach().item()))
        decoder.assert_still_frozen()
    values = param.detach().cpu().to(dtype=torch.bfloat16)
    e = empty_episodic(
        n_slots=n_slots,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
        dtype=torch.float32,
        kv_dtype=torch.bfloat16,
    )
    e.keys = keys.to(dtype=torch.bfloat16)
    e.values = values
    e.occupancy = occupancy
    e.strength = strength
    saved = chassis.state.clone()
    chassis.state = IntegratedMemoryState(E=e, work_package=WORK_PACKAGE)
    correct = 0
    for event in targets:
        pred = int(chassis.probe(cue_ids(event))[0, -1].argmax().item())
        correct += int(pred == event.answer_token)
    chassis.state = saved
    acc = correct / float(n) if n else 0.0
    return {
        "promoted_to_main_path": False,
        "steps": steps,
        "final_loss": losses[-1] if losses else None,
        "accuracy": acc,
        "n": n,
        "useful_e_exists": acc >= DIRECTEOPT_USEFUL,
        "optimized": "compact_E.values_bf16",
        "reader_frozen": True,
        "backbone_frozen": True,
        "key_pca_frozen": True,
        "alt_b_frozen": True,
        "router_frozen": True,
        "compact_bytes": inherited_compact_bytes(
            IntegratedMemoryState(E=e, work_package=WORK_PACKAGE)
        ),
    }


def oracle_canary(
    chassis: IntegratedChassis,
    pca: Any,
    alt_b: Any,
    cfg: PhaseEConfig,
    bindings: list[OracleBinding],
) -> dict[str, Any]:
    decoder = chassis.decoder
    intact = build_dual_projected_oracle_episodic(
        decoder,
        bindings,
        pca,
        alt_b,
        n_slots=cfg.chassis.episodic.n_slots,
        value_scale=SEALED_VALUE_SCALE,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
    )
    saved = chassis.state.clone()
    chassis.state = oracle_state_from_e(intact, work_package=WORK_PACKAGE)
    intact_results = [probe_binding(chassis, b) for b in bindings]
    o1_pass = all(r.correct for r in intact_results)
    cond = {}
    for name, fn in (
        ("o2_permuted", permute_values),
        ("o2_erased", erase_bank),
        ("o2_random", lambda e: random_same_shape(e, seed=0)),
        ("o2_wrong_donor", permute_values),
    ):
        chassis.state = oracle_state_from_e(fn(intact.clone()), work_package=WORK_PACKAGE)
        cond[name] = [probe_binding(chassis, b) for b in bindings]
    chassis.state = oracle_state_from_e(intact, work_package=WORK_PACKAGE)
    chassis.apply_intervention("force-no-memory", scope="e01-canary")
    none_results = [probe_binding(chassis, b) for b in bindings]
    chassis.runtime = RuntimeOverrides()
    chassis.state = oracle_state_from_e(intact, work_package=WORK_PACKAGE)
    swap_ok = True
    if len(bindings) >= 2:
        donor = oracle_state_from_e(permute_values(intact.clone()), work_package=WORK_PACKAGE)
        intact_state = oracle_state_from_e(intact, work_package=WORK_PACKAGE)
        swapped = substitute_slot(intact_state, donor, bindings[0].slot)
        chassis.state = swapped
        pred = probe_binding(chassis, bindings[0]).predicted_id
        swap_ok = pred != bindings[0].answer_token
        chassis.state = intact_state
        other = probe_binding(chassis, bindings[1])
        chassis.state = swapped
        other_after = probe_binding(chassis, bindings[1])
        if bindings[1].slot != bindings[0].slot:
            swap_ok = swap_ok and other_after.predicted_id == other.predicted_id
    chassis.runtime = RuntimeOverrides()
    chassis.state = oracle_state_from_e(intact, work_package=WORK_PACKAGE)
    classification = classify_interface(
        o1={"passed": o1_pass},
        intact_results=intact_results,
        permuted_results=cond["o2_permuted"],
        erased_results=cond["o2_erased"],
        random_results=cond["o2_random"],
        wrong_donor_results=cond["o2_wrong_donor"],
        swap_ok=swap_ok,
        thresholds=cfg.thresholds,
    )
    chassis.state = saved
    return {
        "classification": classification,
        "selective_pass": classification == SELECTIVE_PASS,
        "intact_accuracy": _accuracy(intact_results),
        "permuted_accuracy": _accuracy(cond["o2_permuted"]),
        "erased_accuracy": _accuracy(cond["o2_erased"]),
        "random_accuracy": _accuracy(cond["o2_random"]),
        "wrong_donor_accuracy": _accuracy(cond["o2_wrong_donor"]),
        "force_no_memory_accuracy": _accuracy(none_results),
        "n": len(bindings),
        "namespace": "r01_engineering_holdout_64000_canary_only",
    }


def slot_interventions(
    chassis: IntegratedChassis, episode: PersistenceEpisode
) -> tuple[bool, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    ok = True
    if chassis.state.E is None or len(episode.probes) < 2:
        return True, rows
    original = chassis.state.clone()
    baseline = probe_episode(chassis, episode)
    donor_e = permute_values(chassis.state.E)
    donor_state = IntegratedMemoryState(E=donor_e, work_package=WORK_PACKAGE)
    chassis.state = donor_state
    wrong = probe_episode(chassis, episode)
    n = episode.n_bindings
    expected_wrong = 1.0 if n == 1 else 0.0
    wrong_ok = abs(wrong["accuracy"] - expected_wrong) < 1e-9 or (
        n >= 2 and wrong["accuracy"] <= F03_CONTROL_MAX_ACCURACY
    )
    rows.append(
        {
            "kind": "wrong_valid_whole_e_donor",
            "accuracy": wrong["accuracy"],
            "ok": int(wrong_ok),
        }
    )
    ok = ok and wrong_ok
    chassis.state = original.clone()
    from pom_resa_full.backbone.read_interfaces import cosine_top1_select

    probe0 = episode.probes[0]
    q0 = chassis.writer.encode_key(chassis.decoder, cue_ids(probe0)).unsqueeze(0)
    _, alpha, occupied = cosine_top1_select(q0, original.E)  # type: ignore[arg-type]
    target_slot = int(alpha[0].argmax().item()) if occupied else 0
    swapped = substitute_slot(original, donor_state, target_slot)
    chassis.state = swapped
    after0 = int(chassis.probe(cue_ids(probe0))[0, -1].argmax().item())
    probe1 = episode.probes[1]
    after1 = int(chassis.probe(cue_ids(probe1))[0, -1].argmax().item())
    q1 = chassis.writer.encode_key(chassis.decoder, cue_ids(probe1)).unsqueeze(0)
    _, alpha1, _ = cosine_top1_select(q1, original.E)  # type: ignore[arg-type]
    slot1 = int(alpha1[0].argmax().item())
    targeted_changed = after0 != probe0.answer_token
    unrelated_hold = True if slot1 == target_slot else after1 == probe1.answer_token
    sub_ok = (not targeted_changed and n == 1) or (targeted_changed and unrelated_hold)
    rows.append(
        {
            "kind": "targeted_correct_slot_donor",
            "target_slot": target_slot,
            "pred0": after0,
            "pred1": after1,
            "ok": int(sub_ok),
        }
    )
    ok = ok and sub_ok
    chassis.state = original.clone()
    sham = sham_restore(original, sham_pair_id="e01-sham", intervention_id="sham-e01")
    chassis.state = sham
    sham_probe = probe_episode(chassis, episode)
    sham_ok = abs(sham_probe["accuracy"] - baseline["accuracy"]) < 1e-9
    rows.append(
        {"kind": "sham_substitution", "accuracy": sham_probe["accuracy"], "ok": int(sham_ok)}
    )
    ok = ok and sham_ok
    chassis.state = original.clone()
    assert chassis.state.E is not None
    erased = isolate_occupied_slot(chassis.state.E, target_slot)
    chassis.state = IntegratedMemoryState(E=erased, work_package=WORK_PACKAGE)
    erased_pred = int(chassis.probe(cue_ids(probe0))[0, -1].argmax().item())
    erased_target = erased_pred == probe0.answer_token
    rows.append(
        {
            "kind": "slot_erase_others",
            "target_still_correct_when_only_slot_kept": int(erased_target),
            "ok": int(erased_target),
        }
    )
    ok = ok and erased_target
    chassis.state = original.clone()
    assert original.E is not None and chassis.state.E is not None
    try:
        assert_untouched_slots(original.E, chassis.state.E, touched=set())
        ident_ok = True
    except Exception:
        ident_ok = False
    rows.append({"kind": "untouched_slot_identity", "ok": int(ident_ok)})
    ok = ok and ident_ok
    chassis.state = original
    _ = baseline
    return ok, rows


def _qwen3_8b_tokenizer() -> Any:
    from transformers import AutoTokenizer

    from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_MODEL_ID, QWEN3_8B_TOKENIZER_REVISION

    return AutoTokenizer.from_pretrained(
        QWEN3_8B_MODEL_ID,
        revision=QWEN3_8B_TOKENIZER_REVISION,
        local_files_only=True,
    )


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
    router_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_phase_e_config(config_path())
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
    mapped = torch.load(router_path, map_location="cpu", weights_only=True)
    router.load_state_dict(mapped)
    chassis = build_e01_chassis(cfg, decoder, pca, alt_b, router=router, state=state)
    from pom_resa_full.interventions.restore import SNAPSHOT_INPUT

    input_ids = torch.load(snapshot / SNAPSHOT_INPUT, map_location="cpu", weights_only=True)
    logits = chassis.probe(input_ids)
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
        "use_cache": False,
    }
    torch.save(logits.detach().cpu(), out_dir_path / "logits.pt")
    write_json(out_dir_path / "worker_result.json", result)
    decoder.assert_still_frozen()
    return result


def run_g01_d01f2_e01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_e01_provenance()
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
    out = out_dir()
    if out.name in {D01F2_DIR_NAME, D01F2_D01_DIR_NAME, R01_DIR_NAME}:
        raise InvalidConfigError("refusing to write into a sealed historical directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    generator = freeze_generator_registration()
    training_policy = freeze_training_policy()
    pass_thresholds = freeze_pass_thresholds()
    geometry_thresholds = freeze_geometry_thresholds()
    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": "qualify Qwen3-8B episodic writer portability from frozen R01 reader",
        "does_not_train_fevg": True,
        "does_not_migrate": True,
        "does_not_install_schema_0_3": True,
        "does_not_activate_cpsi_beyond_fixed_raw_commit": True,
        "does_not_activate_s": True,
        "does_not_activate_f": True,
        "does_not_activate_p_sep": True,
        "does_not_activate_learned_f07": True,
        "does_not_open_61000": True,
        "does_not_use_62000_63999": True,
        "does_not_freeze_c01": True,
        "does_not_implement_f12": True,
        "does_not_run_memorytrap_training": True,
        "does_not_retune_scale": True,
        "does_not_train_or_select_on_r01_64000": True,
        "sealed_encode_value_scale": SEALED_VALUE_SCALE,
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
        "r01_report_commit": identity["r01_report_commit"],
        "entry_gate": R01_CLASS_A,
        "training_policy": training_policy,
        "pass_thresholds": pass_thresholds,
        "geometry_thresholds": geometry_thresholds,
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
    write_json(
        out / "reader_pin.json",
        {
            "backbone": pin_payload(),
            "key_pca_w_down_sha256": pca.w_down_sha256(),
            "alt_b_w_down_sha256": alt_b.w_down_sha256(),
            "pca_npy": str(pca_path),
            "alt_b_npy": str(alt_b_path),
            "injection": "gated_residual_after_final_rmsnorm_lm_head_input",
            "gate": 1.0,
            "encode_value_scale": SEALED_VALUE_SCALE,
            "address": "cosine_top1_v1",
            "source_tensor": "model.layers.35.mlp.down_proj.weight",
        },
    )
    write_json(out / "writer_training_manifest.json", training_policy)

    tokenizer = _qwen3_8b_tokenizer()
    blocked = blocked_tokens(r01_path=r01_holdout_path())
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    geom_pool = sample_pool(
        eligible=eligible,
        seed_hex=e01_seed(GEOMETRY_DEV_OFFSET, namespace=E01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=set(),
    )
    used = set(geom_pool)
    train_pool = sample_pool(
        eligible=eligible,
        seed_hex=e01_seed(TRAINING_DEV_OFFSET, namespace=E01_DEV_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    used |= set(train_pool)
    hold_pool = sample_pool(
        eligible=eligible,
        seed_hex=e01_seed(GOVERNING_SEED_OFFSET, namespace=E01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=used,
    )
    geom_bindings = geometry_bindings(geom_pool)
    cfg = load_phase_e_config(config_path())
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("writer value_scale drifted from sealed 50")

    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    backbone_hash = tensor_sha256(decoder.unembedding_weight()[:8].contiguous())
    geometry = run_deployed_key_geometry(decoder, geom_bindings, pca, cfg.geometry)
    write_json(out / "deployed_key_geometry.json", geometry)
    if geometry["geometry_blocked"]:
        primary = CLASS_B
        _finalize_blocked(
            out,
            primary,
            identity,
            d01f2_snap,
            d01f2_d01_snap,
            r01_snap,
            geometry,
            t0,
            persist_ledger,
            backbone_hash,
        )
        return {"summary": {"primary": primary}, "out_dir": str(out), "primary": primary}

    chassis = build_e01_chassis(cfg, decoder, pca, alt_b)
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("expected IndependentScoreTopKRouter")
    if tuple(chassis.router.scorer.weight.shape) != (32, 1024):
        raise InvalidConfigError("router is not Linear(1024, 32)")
    params = list(chassis.router.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.training.lr)
    tbptt = build_tbptt()
    dev_eps = iter_dev_episodes(
        train_pool, episodes_per_load=cfg.training.episodes_per_load, seed=cfg.training.seed
    )
    hold_eps = iter_holdout_episodes(hold_pool)
    write_json(
        out / "holdout_manifest.json",
        {
            "namespace": E01_HOLDOUT_NAMESPACE,
            "seed_offset": GOVERNING_SEED_OFFSET,
            "variant_seed_offset": VARIANT_SEED_OFFSET,
            "n_episodes": len(hold_eps),
            "loads": list(LOADS),
            "variants": list(VARIANTS),
            "frozen_before_inspection": True,
            "episodes": [
                {
                    "n_bindings": ep.n_bindings,
                    "variant": ep.variant,
                    "seed": ep.seed,
                    "partition": ep.partition,
                }
                for ep in hold_eps
            ],
        },
    )
    curves: list[dict[str, Any]] = []
    interference_rows: list[dict[str, Any]] = []
    unique_slots: set[int] = set()
    nonlocal_writes = False
    for ep_i, episode in enumerate(dev_eps):
        try:
            writes = run_episode_writes(
                chassis,
                episode,
                train_router=True,
                optimizer=optimizer,
                entropy_weight=cfg.training.aux_entropy_weight,
            )
        except Exception as exc:
            if "untouched slot" in str(exc):
                nonlocal_writes = True
            raise
        interference_rows.extend(writes)
        unique_slots.update(int(r["selected_slot"]) for r in writes if int(r["selected_slot"]) >= 0)
        probed = probe_episode(chassis, episode)
        nll_mean = 0.0
        if probed["n"]:
            nll_mean = sum(float(p["nll"]) for p in probed["probes"]) / float(probed["n"])
        curves.append(
            {
                "episode": ep_i,
                "partition": "dev",
                "variant": episode.variant,
                "n_bindings": episode.n_bindings,
                "accuracy": probed["accuracy"],
                "nll": nll_mean,
                "unique_slots_so_far": len(unique_slots),
                "tbptt_horizon": tbptt.horizon,
            }
        )
    write_json(out / "development_training_curves.json", {"episodes": curves})
    router_path = out / "router_static.pt"
    torch.save(chassis.router.state_dict(), router_path)
    router_sha = sha256_file(router_path)

    gmem_router = FirstEmptyRouter(n_slots=cfg.chassis.episodic.n_slots, top_k=1)
    gmem_chassis = build_e01_chassis(cfg, decoder, pca, alt_b, router=gmem_router)
    holdout_rows: list[dict[str, Any]] = []
    qualifying_state: IntegratedMemoryState | None = None
    qualifying_episode: PersistenceEpisode | None = None
    for episode in hold_eps:
        writes = run_episode_writes(
            chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        interference_rows.extend(writes)
        sparse = probe_episode(chassis, episode)
        sparse_state = chassis.state.clone()
        if episode.variant == "plain" and episode.n_bindings == max(LOADS):
            qualifying_state = sparse_state.clone()
            qualifying_episode = episode
        chassis.reset_episodic()
        no_state = probe_episode(chassis, episode)
        chassis.state = sparse_state.clone()
        erased = _eval_bank(chassis, episode, erase_bank)
        chassis.state = sparse_state.clone()
        rnd = _eval_bank(
            chassis, episode, lambda e: random_same_shape(e, seed=cfg.training.seed + 7)
        )
        chassis.state = sparse_state.clone()
        wrong = _eval_bank(chassis, episode, permute_values)
        chassis.state = sparse_state.clone()
        sham = sham_restore(sparse_state, sham_pair_id="hold-sham", intervention_id="sham-hold")
        chassis.state = sham
        sham_acc = probe_episode(chassis, episode)
        chassis.state = sparse_state.clone()
        chassis.apply_intervention("force-no-memory", scope="e01-hold")
        force = probe_episode(chassis, episode)
        chassis.runtime = RuntimeOverrides()
        chassis.state = sparse_state
        ceiling = _full_context_ceiling(decoder, episode)
        gmem_writes = run_episode_writes(
            gmem_chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        _ = gmem_writes
        gmem = probe_episode(gmem_chassis, episode)
        holdout_rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "seed": episode.seed,
                "sparse_e": sparse["accuracy"],
                "gmem": gmem["accuracy"],
                "no_state": no_state["accuracy"],
                "erased": erased["accuracy"],
                "random": rnd["accuracy"],
                "wrong_valid_donor": wrong["accuracy"],
                "matched_sham_restore": sham_acc["accuracy"],
                "force_no_memory": force["accuracy"],
                "full_context_ceiling": ceiling["accuracy"],
                "n": sparse["n"],
            }
        )
        unique_slots.update(int(r["selected_slot"]) for r in writes if int(r["selected_slot"]) >= 0)

    intervention_ok = True
    intervention_rows: list[dict[str, Any]] = []
    if qualifying_episode is not None:
        run_episode_writes(
            chassis, qualifying_episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        intervention_ok, intervention_rows = slot_interventions(chassis, qualifying_episode)
        if qualifying_state is None:
            qualifying_state = chassis.state.clone()

    plain_rows = [r for r in holdout_rows if r["variant"] == "plain"]
    variant_rows = [r for r in holdout_rows if r["variant"] != "plain"]
    hold_n = max(sum(int(r["n"]) for r in plain_rows), 1)
    writer_hold_acc = sum(float(r["sparse_e"]) * int(r["n"]) for r in plain_rows) / hold_n
    null_acc = sum(float(r["no_state"]) * int(r["n"]) for r in plain_rows) / hold_n
    writer_plain_pass = writer_hold_acc > null_acc and writer_hold_acc >= F03_WRITER_MIN_ACCURACY
    interference_pass = True
    for row in variant_rows:
        if not (
            float(row["sparse_e"]) >= VARIANT_MIN_ACCURACY
            and float(row["sparse_e"]) > float(row["no_state"])
        ):
            interference_pass = False
    gmem_acc = (
        sum(float(r["gmem"]) * int(r["n"]) for r in plain_rows) / hold_n if plain_rows else 0.0
    )
    learned_utility_earned = writer_hold_acc > gmem_acc + 1e-12
    n_slots = cfg.chassis.episodic.n_slots
    n_target_writes = sum(1 for r in interference_rows if r["role"] == "target")
    slot_coverage = len(unique_slots) / float(max(n_slots, 1))
    collapse = n_target_writes >= 8 and slot_coverage < cfg.writer.collapse_min_unique_frac
    if collapse:
        nonlocal_writes = True

    r01_bindings = load_r01_holdout_bindings(path=r01_holdout_path())
    canary = oracle_canary(chassis, pca, alt_b, cfg, r01_bindings)
    write_json(out / "oracle_reader_regression.json", canary)

    directeopt: dict[str, Any] | None = None
    if (
        (not writer_plain_pass)
        and canary.get("selective_pass")
        and not geometry["geometry_blocked"]
    ):
        targets = hold_eps[0].probes if hold_eps else ()
        directeopt = run_direct_eopt_dual(
            chassis,
            pca,
            alt_b,
            targets,
            steps=cfg.direct_eopt.steps,
            lr=cfg.direct_eopt.lr,
        )
    write_json(
        out / "optional_direct_eopt.json",
        directeopt or {"ran": False, "reason": "writer_gate_not_failed"},
    )

    restore: dict[str, Any] = {"ran": False}
    hidden_carrier = bool(chassis.hidden_carrier_scan())
    native = native_4096_present(chassis.state)
    compact_live = inherited_compact_bytes(chassis.state)
    compact_ok = compact_live <= HARD_CEILING_BYTES and not native
    if qualifying_state is not None:
        chassis.state = qualifying_state
        cue = cue_ids(qualifying_episode.probes[0]) if qualifying_episode else torch.tensor([[1]])
        parent_logits = chassis.probe(cue)
        snap = out / "restore" / "snapshot"
        write_restore_snapshot(
            snap, state=chassis.state, input_ids=cue, logits=parent_logits, backbone_state=None
        )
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
                "g01-d01f2-e01-restore-worker",
                "--snapshot",
                str(snap),
                "--alt-b",
                str(alt_b_path),
                "--pca",
                str(pca_path),
                "--router",
                str(router_path),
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
        logits_ok = float(logit_cmp["max_abs"]) <= cfg.thresholds.restore_logits_max_abs
        no_carriers = list(worker["hidden_carriers"]) == []
        restore_ok = bool(
            hash_ok
            and behavior_ok
            and logits_ok
            and no_carriers
            and int(worker["pid"]) != parent_pid
            and not worker.get("native_4096_present")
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
            "logits_max_abs": logit_cmp["max_abs"],
            "hidden_carriers_worker": worker["hidden_carriers"],
            "native_4096_present": worker["native_4096_present"],
        }
        decoder = build_qwen3_8b(cfg.chassis.backbone)
        chassis = build_e01_chassis(cfg, decoder, pca, alt_b)
        if not isinstance(chassis.router, IndependentScoreTopKRouter):
            raise InvalidConfigError("expected IndependentScoreTopKRouter")
        chassis.router.load_state_dict(
            torch.load(router_path, map_location="cpu", weights_only=True)
        )
        chassis.state = qualifying_state
    else:
        restore_ok = False
        restore = {"ran": False, "ok": False, "reason": "no_qualifying_state"}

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
        "did_not_copy_r01_131584": True,
        "s_off": True,
        "native_4096_present": native,
        "recomputed_from_actual_tensors": True,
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
        },
    )
    write_json(out / "restore_replay.json", restore)
    _write_csv(out / "heldout_binding.csv", holdout_rows)
    _write_csv(out / "load_ladder.csv", [r for r in holdout_rows if r["variant"] == "plain"])
    _write_csv(out / "interference_per_write.csv", interference_rows)
    _write_csv(out / "slot_interventions.csv", intervention_rows)
    routing = {
        "unique_slots": len(unique_slots),
        "unique_frac": slot_coverage,
        "collapsed": collapse,
        "parameter_class": "Linear(1024, 32)",
        "n_parameters": int(sum(p.numel() for p in params)),
        "learned_router_holdout_plain": writer_hold_acc,
        "first_empty_holdout_plain": gmem_acc,
        "learned_router_utility_earned": learned_utility_earned,
        "router_checkpoint_sha256": router_sha,
        "router_checkpoint_git_tracked": False,
    }
    write_json(out / "routing_diagnostics.json", routing)
    _write_comparator(
        out / "comparator_summary.md",
        holdout_rows,
        writer_hold_acc,
        gmem_acc,
        learned_utility_earned,
    )

    primary = classify_e01(
        hidden_carrier=hidden_carrier,
        native_4096=native,
        geometry_blocked=False,
        restore_ok=bool(restore.get("ok")),
        nonlocal_writes=nonlocal_writes or (not intervention_ok),
        writer_plain_pass=writer_plain_pass,
        interference_pass=interference_pass,
        canary_ok=bool(canary.get("selective_pass")),
        compact_ok=compact_ok,
        directeopt_ran=directeopt is not None,
        directeopt_pass=None if directeopt is None else bool(directeopt.get("useful_e_exists")),
    )
    a_requirements = {
        "frozen_8b_reader_selective_pass": bool(canary.get("selective_pass")),
        "forward_writer_forms_heldout_oneshot": writer_plain_pass,
        "plain_load_ladder_above_nulls": writer_plain_pass,
        "multi_binding_selectivity": writer_plain_pass and interference_pass,
        "f03_portability_gate": writer_plain_pass and interference_pass,
        "targeted_slot_substitution_localized": intervention_ok,
        "untouched_slots_byte_identical": not nonlocal_writes,
        "fresh_process_restore": bool(restore.get("ok")),
        "compact_le_262144": compact_ok,
        "no_native_4096": not native,
        "hidden_carrier_clean": not hidden_carrier,
        "backbone_hash_unchanged": after_hash == backbone_hash,
    }
    if primary == CLASS_A and not all(a_requirements.values()):
        primary = CLASS_F if not intervention_ok else CLASS_G
    scientific = {
        "primary": primary,
        "allowed_classes": list(ALLOWED_CLASSES),
        "a_requirements": a_requirements,
        "writer_plain_accuracy": writer_hold_acc,
        "null_accuracy": null_acc,
        "gmem_accuracy": gmem_acc,
        "learned_router_utility_earned": learned_utility_earned,
        "interference_pass": interference_pass,
        "swap_ok": intervention_ok,
        "canary": canary.get("classification"),
        "geometry_blocked": False,
        "restore_ok": restore.get("ok"),
        "compact_bytes": compact_live,
        "opened_61000": False,
        "trained_fevg": False,
        "migrated": False,
        "schema_0_3_installed": False,
        "p_sep": False,
        "r01_report_commit": identity["r01_report_commit"],
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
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
        "writer_plain_accuracy": writer_hold_acc,
        "gmem_accuracy": gmem_acc,
        "learned_router_utility_earned": learned_utility_earned,
        "compact_bytes": compact_live,
        "restore_ok": restore.get("ok"),
        "canary": canary.get("classification"),
        "r01_report_commit": identity["r01_report_commit"],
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
            **file_record(router_path, git_tracked=False),
            "role": "static_writer_router_checkpoint",
            "sha256": router_sha,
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
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F2-E01 local Qwen3-8B episodic writer portability; USD not estimated"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "primary": primary}


def _write_comparator(
    path: Path,
    rows: list[dict[str, Any]],
    sparse_acc: float,
    gmem_acc: float,
    earned: bool,
) -> None:
    lines = [
        "# G01-D01F2-E01 comparator summary",
        "",
        "Held-out engineering evaluation. Sparse routed E vs GMem-like matched",
        "first-empty fill. Learned-router superiority is unearned on a tie.",
        "",
        (
            "| n | variant | sparse-E | GMem | no-state | erased | random | "
            "wrong-donor | sham | force_none | ceiling |"
        ),
        "|--:|---|---------:|-----:|---------:|-------:|-------:|------------:|-----:|-----------:|--------:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['n_bindings']} | {row['variant']} | {row['sparse_e']:.3f} | "
            f"{row['gmem']:.3f} | {row['no_state']:.3f} | {row['erased']:.3f} | "
            f"{row['random']:.3f} | {row['wrong_valid_donor']:.3f} | "
            f"{row['matched_sham_restore']:.3f} | {row['force_no_memory']:.3f} | "
            f"{row['full_context_ceiling']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"- Weighted plain sparse-E accuracy: {sparse_acc:.4f}",
            f"- Weighted plain GMem accuracy: {gmem_acc:.4f}",
            f"- Learned-router utility earned: {earned}",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _finalize_blocked(
    out: Path,
    primary: str,
    identity: dict[str, str],
    d01f2_snap: dict[str, Any],
    d01f2_d01_snap: dict[str, Any],
    r01_snap: dict[str, Any],
    geometry: dict[str, Any],
    t0: float,
    persist_ledger: bool,
    backbone_hash: str,
) -> None:
    for name, payload in (
        ("development_training_curves.json", {"episodes": [], "skipped": True}),
        ("holdout_manifest.json", {"skipped": True, "reason": CLASS_B}),
        ("routing_diagnostics.json", {"skipped": True}),
        ("restore_replay.json", {"ran": False, "reason": CLASS_B}),
        ("oracle_reader_regression.json", {"skipped": True, "reason": CLASS_B}),
        ("optional_direct_eopt.json", {"ran": False, "reason": CLASS_B}),
        ("slot_interventions.csv", None),
        ("heldout_binding.csv", None),
        ("load_ladder.csv", None),
        ("interference_per_write.csv", None),
    ):
        if name.endswith(".csv"):
            _write_csv(out / name, [])
        elif payload is not None:
            write_json(out / name, payload)
    (out / "comparator_summary.md").write_text(
        "# comparator skipped: deployed key geometry blocked\n", encoding="utf-8"
    )
    write_json(out / "compact_boundary_audit.json", {"skipped": True, "reason": CLASS_B})
    write_json(out / "state_census.json", {"skipped": True})
    write_json(
        out / "hidden_carrier_audit.json",
        {"hidden_carrier_found": False, "backbone_hash": backbone_hash},
    )
    scientific = {"primary": primary, "geometry_blocked": True, "geometry": geometry}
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
    _ = identity
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description="G01-D01F2-E01 blocked at deployed key geometry; USD not estimated",
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=_peak_alloc_bytes(),
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
                failed_run=True,
            )
        )


def main() -> int:
    payload = run_g01_d01f2_e01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
