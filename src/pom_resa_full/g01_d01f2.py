"""G01-D01F2: Qwen3-8B backbone migration feasibility qualification.

Feasibility only. Does not train FEVG, migrate the canonical 0.6B G01 branch,
install live compact schema 0.3, open 61000, evaluate 63000, freeze C01,
implement F12, activate F / learned F07, or enable P_sep.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.projected_reader import (
    ProjectedGatedResidualInterface,
    ProjectedMatchedKVWriter,
    build_projected_oracle_episodic,
)
from pom_resa_full.backbone.qwen3_8b import (
    KIND_QWEN3_8B,
    QWEN3_8B_ATTN_IMPLEMENTATION,
    QWEN3_8B_DTYPE_NAME,
    QWEN3_8B_HIDDEN,
    QWEN3_8B_TOKENIZER_REVISION,
    build_qwen3_8b,
    pin_payload,
    tokenizer_and_generation_semantics,
)
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    CANONICAL_N_SLOTS,
    CANONICAL_S_DIM,
    StaticSharedProjection,
    pca_tied_projection,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import (
    ChassisConfig,
    ConsolidatorSpec,
    ContextCurriculumSpec,
    CurriculumSpec,
    FrozenReaderConfig,
    ReaderSpec,
    SOperatorSpec,
    ThresholdSpec,
    TrainingSpec,
    WriterSpec,
    load_frozen_reader_config,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    erase_bank,
    isolate_occupied_slot,
    load_oracle_bindings,
    oracle_state_from_e,
    permute_values,
    random_same_shape,
)
from pom_resa_full.eval.oracle_reader import (
    SELECTIVE_PASS,
    _accuracy,
    classify_interface,
    donor_answer_for,
    evaluate_condition,
    probe_binding,
)
from pom_resa_full.eval.s_qualification import classify_squal
from pom_resa_full.f03_runner import _probe_episode, _run_episode_writes
from pom_resa_full.f04_runner import run_revision_episode
from pom_resa_full.f05_runner import _donor_rows, _readout_rows, _train_s
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.interventions.runtime import make_intervention_id
from pom_resa_full.interventions.slot_swap import substitute_slot
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.memory.governance import AlwaysUseEGovernance
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.schema import (
    SCHEMA_VERSION,
    empty_context,
    empty_episodic,
    empty_state,
)
from pom_resa_full.state.serializer import load_state, save_state
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    assert_context_dev_holdout_disjoint,
    assert_dev_holdout_disjoint,
    iter_context_dev_episodes,
    iter_context_holdout_episodes,
    iter_dev_episodes,
    iter_holdout_episodes,
    iter_revision_dev_episodes,
    iter_revision_holdout_episodes,
)

WORK_PACKAGE = "G01-D01F2"
DIR_NAME = "G01_D01F2_8B_Feasibility"
FEASIBILITY_BRANCH = "resa-full/g01-qwen3-8b-feasibility"
ADOPTED_8B_BRANCH = "resa-full/g01-qwen3-8b-v1"
S01_EVIDENCE_COMMIT = "5f5c6ed6b451ec2d9c5055669c4ad100b55c498f"
S01_REPORT_COMMIT = "6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0"
D01F1_002_REPORT_COMMIT = "0f3465ae34911bbc263edfdaf66df9e59ff9306d"
D01F1_002_EVIDENCE_COMMIT = "230b05117527fecb3dcf45be5f80a1c737dee71e"
USER_OBSERVED_CUMULATIVE_USD = 42.34
WRITER_MIN_HOLDOUT = 0.75
INFERENCE_CTX = (128, 256, 512, 1024)
SIDECAR_CTX = (128, 256, 512)

CLASS_A = "RESA_8B_MIGRATION_FEASIBLE"
CLASS_A_UNRESOLVED = "RESA_8B_MIGRATION_FEASIBLE_WITH_SERVING_PARITY_UNRESOLVED"
CLASS_B = "COMPUTE_LIMITED_8B_SIDECAR_TRAINING"
CLASS_C = "8B_READER_INTERFACE_NOT_QUALIFIED"
CLASS_D = "8B_E_WRITER_PORTABILITY_LIMITATION"
CLASS_E = "8B_CPSI_PORTABILITY_LIMITATION"
CLASS_F = "8B_STATE_BUDGET_INCOMPATIBLE"
CLASS_G = "INVALID_DUE_TO_HIDDEN_CARRIER_OR_LEAKAGE"

PRESERVED_MEMTRAP = {
    "Qwen3-0.6B": {"delta_t_minus_n": 0.00546875, "supported": False},
    "Qwen3-1.7B": {"delta_t_minus_n": -0.02578125, "supported": False},
    "Qwen3-8B": {"delta_t_minus_n": -0.15859375, "supported": True},
    "Qwen3-30B-A3B-Instruct-2507": {"delta_t_minus_n": -0.190625, "supported": True},
}

PREREGISTERED_READER_OPS: tuple[dict[str, Any], ...] = (
    {
        "id": "OP-A",
        "interface": "gated_residual",
        "address_mode": "cosine_top1_v1",
        "injection_layer": -1,
        "value_scale": 50.0,
        "projection": "pca_unembed_tied",
        "rationale": (
            "Production 0.6B analogue at last residual with backbone-determined "
            "PCA projection; value_scale sealed at 50."
        ),
    },
    {
        "id": "OP-B",
        "interface": "gated_residual",
        "address_mode": "cosine_top1_v1",
        "injection_layer": -1,
        "value_scale": 200.0,
        "projection": "pca_unembed_tied",
        "rationale": (
            "Same interface and PCA projection; value_scale *4 to compensate "
            "expected 1024/4096 subspace energy."
        ),
    },
    {
        "id": "OP-C",
        "interface": "gated_residual",
        "address_mode": "cosine_softmax_v1",
        "injection_layer": -1,
        "value_scale": 50.0,
        "projection": "pca_unembed_tied",
        "rationale": "Same injection family; R01 addresser alternative cosine_softmax_v1.",
    },
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "model_pin.json",
    "serving_semantics.json",
    "local_memory_fit.csv",
    "sidecar_backprop_fit.csv",
    "f02_oracle_qualification.json",
    "e_portability.json",
    "cpsi_portability.json",
    "s_portability.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "resource_profile.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "manifest.json",
)


def g01_d01f2_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_feasibility.yaml"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def assert_allowed_8b_lineage_branch() -> str:
    """HEAD may be the feasibility lineage or the adopted 8B G01 substrate.

    The feasibility branch remains frozen at the S01 REPORT commit once the
    adopted branch exists. Canonical 0.6B G01 is never rewritten.
    """
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch not in {FEASIBILITY_BRANCH, ADOPTED_8B_BRANCH}:
        raise InvalidConfigError(
            f"expected {FEASIBILITY_BRANCH} or {ADOPTED_8B_BRANCH}, found {branch}"
        )
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    feasibility_head = _git("rev-parse", FEASIBILITY_BRANCH)
    if branch == ADOPTED_8B_BRANCH and feasibility_head != S01_REPORT_COMMIT:
        raise InvalidConfigError(
            "feasibility branch must remain frozen at S01 REPORT "
            f"{S01_REPORT_COMMIT}, found {feasibility_head}"
        )
    return branch


def assert_feasibility_branch() -> dict[str, str]:
    branch = assert_allowed_8b_lineage_branch()
    g01_head = _git("rev-parse", G01_BRANCH)
    parent = _git("rev-parse", f"{D01F1_002_REPORT_COMMIT}^")
    if parent != D01F1_002_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F1-002 report commit is missing required evidence parent")
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "g01_reference_head": g01_head,
        "evidence_parent": parent,
        "merge_base": merge_base,
        "feasibility_head": _git("rev-parse", FEASIBILITY_BRANCH),
        "s01_report_commit": S01_REPORT_COMMIT,
        "s01_evidence_commit": S01_EVIDENCE_COMMIT,
    }


def assert_firewalls() -> None:
    assert_promoted_61000_untouched()
    if G01_PROMOTED_OFFSET != 61000:
        raise InvalidConfigError("promoted offset drifted")
    if MT3_PROMOTED_NAMESPACE_START != 63000:
        raise InvalidConfigError("MT3 promoted namespace drifted")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 complete-release freeze must remain blocked")


def classify_feasibility(
    *,
    inference_ok: bool,
    sidecar_ok: bool,
    f02_selective: bool,
    e_ok: bool | None,
    cpsi_ok: bool | None,
    s_blocking: bool,
    carrier_bytes: int,
    hidden_carrier: bool,
    serving_unresolved: bool,
) -> str:
    """Preregistered decision tree. Do not invent a class after seeing results."""
    if hidden_carrier:
        return CLASS_G
    if carrier_bytes > HARD_CEILING_BYTES:
        return CLASS_F
    if s_blocking:
        return CLASS_F
    if not inference_ok or not sidecar_ok:
        return CLASS_B
    if not f02_selective:
        return CLASS_C
    if e_ok is not True:
        return CLASS_D
    if cpsi_ok is not True:
        return CLASS_E
    if serving_unresolved:
        return CLASS_A_UNRESOLVED
    return CLASS_A


def _vocab_size(decoder: FrozenDecoder) -> int:
    return int(decoder.unembedding_weight().shape[0])


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def _peak(device: str) -> dict[str, int]:
    if device.startswith("cuda") and torch.cuda.is_available():
        return {
            "peak_allocated_vram": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_vram": int(torch.cuda.max_memory_reserved()),
        }
    return {"peak_allocated_vram": 0, "peak_reserved_vram": 0}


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


def _f02_chassis(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    state: Any,
    projection: StaticSharedProjection,
    *,
    address_mode: str,
) -> IntegratedChassis:
    reader = replace(
        config.reader, interface="gated_residual", address_mode=address_mode, injection_layer=-1
    )
    flags = replace(
        config.flags,
        enable_E=False,
        enable_Cpsi=False,
        enable_S=False,
        freeze_E_writes=True,
    )
    episodic = replace(
        config.episodic, n_slots=8, key_dim=CANONICAL_E_DIM, value_dim=CANONICAL_E_DIM
    )
    cfg = replace(config, reader=reader, flags=flags, episodic=episodic, work_package=WORK_PACKAGE)
    interface = ProjectedGatedResidualInterface(reader, projection)
    return build_chassis(cfg, decoder=decoder, state=state, memory_interface=interface)


def _evaluate_o1_projected(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    intact: Any,
    binding: OracleBinding,
    thresholds: ThresholdSpec,
    projection: StaticSharedProjection,
    address_mode: str,
) -> dict[str, Any]:
    mem = _f02_chassis(
        config, decoder, oracle_state_from_e(intact), projection, address_mode=address_mode
    )
    with_mem = probe_binding(mem, binding)
    no_mem = _f02_chassis(
        config, decoder, oracle_state_from_e(intact), projection, address_mode=address_mode
    )
    no_mem.apply_intervention("force-no-memory", scope="o1")
    without = probe_binding(no_mem, binding)
    lift = with_mem.logprob_target - without.logprob_target
    passed = True
    if thresholds.o1_require_argmax and not with_mem.correct:
        passed = False
    if lift < thresholds.o1_min_logprob_lift:
        passed = False
    return {
        "interface": "gated_residual",
        "address_mode": address_mode,
        "passed": passed,
        "with_memory_correct": with_mem.correct,
        "with_memory_predicted": with_mem.predicted_id,
        "without_memory_predicted": without.predicted_id,
        "logprob_lift": lift,
        "with_memory_logprob": with_mem.logprob_target,
        "without_memory_logprob": without.logprob_target,
    }


def _slot_swaps_projected(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    intact_e: Any,
    donor_e: Any,
    bindings: list[OracleBinding],
    thresholds: ThresholdSpec,
    projection: StaticSharedProjection,
    address_mode: str,
) -> tuple[bool, list[dict[str, Any]]]:
    intact_state = oracle_state_from_e(intact_e)
    donor_state = oracle_state_from_e(donor_e)
    intact_chassis = _f02_chassis(
        config, decoder, intact_state, projection, address_mode=address_mode
    )
    intact_probes = {b.slot: probe_binding(intact_chassis, b) for b in bindings}
    rows: list[dict[str, Any]] = []
    all_ok = True
    for target in bindings:
        iid = make_intervention_id(
            "slot-substitute", {"slot": str(target.slot), "address_mode": address_mode}
        )
        swapped = substitute_slot(intact_state, donor_state, target.slot, intervention_id=iid)
        chassis = _f02_chassis(config, decoder, swapped, projection, address_mode=address_mode)
        for probe in bindings:
            result = probe_binding(chassis, probe)
            expected = (
                donor_answer_for(bindings, target.slot)
                if probe.slot == target.slot
                else probe.answer_token
            )
            intact_lp = intact_probes[probe.slot].logprob_target
            delta = result.logprob_target - intact_lp
            is_target = probe.slot == target.slot
            if is_target:
                ok = (
                    result.predicted_id == expected
                    if thresholds.slot_swap_target_must_change
                    else True
                )
                if result.predicted_id == probe.answer_token:
                    ok = False
            else:
                ok = True
                if thresholds.slot_swap_unrelated_argmax_must_hold:
                    ok = result.predicted_id == probe.answer_token
                if abs(delta) > thresholds.slot_swap_unrelated_max_logprob_abs_delta:
                    ok = False
            all_ok = all_ok and ok
            rows.append(
                {
                    "kind": "donor",
                    "target_slot": target.slot,
                    "probe_slot": probe.slot,
                    "predicted_id": result.predicted_id,
                    "expected_id": expected,
                    "ok": int(ok),
                }
            )
        sham_id = make_intervention_id("sham", {"slot": str(target.slot)})
        sham_state_e = sham_restore(
            intact_state, sham_pair_id=f"slot-swap:{target.slot}", intervention_id=sham_id
        )
        sham_chassis = _f02_chassis(
            config, decoder, sham_state_e, projection, address_mode=address_mode
        )
        sham_result = probe_binding(sham_chassis, target)
        sham_ok = sham_result.predicted_id == target.answer_token
        all_ok = all_ok and sham_ok
        rows.append(
            {
                "kind": "sham",
                "target_slot": target.slot,
                "probe_slot": target.slot,
                "predicted_id": sham_result.predicted_id,
                "expected_id": target.answer_token,
                "ok": int(sham_ok),
            }
        )
    return all_ok, rows


def qualify_projected_op(
    frozen: FrozenReaderConfig,
    decoder: FrozenDecoder,
    projection: StaticSharedProjection,
    op: dict[str, Any],
) -> dict[str, Any]:
    address_mode = str(op["address_mode"])
    value_scale = float(op["value_scale"])
    bindings = load_oracle_bindings(frozen.oracle)
    intact = build_projected_oracle_episodic(
        decoder,
        bindings,
        projection,
        n_slots=8,
        value_scale=value_scale,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
    )
    donor_bindings = [
        OracleBinding(
            id=f"{b.id}-donor",
            slot=b.slot,
            cue_token=b.cue_token,
            answer_token=bindings[(i + 1) % len(bindings)].answer_token,
        )
        for i, b in enumerate(bindings)
    ]
    donor = build_projected_oracle_episodic(
        decoder,
        donor_bindings,
        projection,
        n_slots=8,
        value_scale=value_scale,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
    )
    permuted = permute_values(intact)
    erased = erase_bank(intact)
    rnd = random_same_shape(intact, seed=frozen.oracle.seed + 17)
    cfg = frozen.chassis
    o1 = _evaluate_o1_projected(
        cfg, decoder, intact, bindings[0], frozen.thresholds, projection, address_mode
    )
    single_ok = True
    single_rows: list[dict[str, Any]] = []
    for binding in bindings:
        isolated = isolate_occupied_slot(intact, binding.slot)
        row = _evaluate_o1_projected(
            cfg, decoder, isolated, binding, frozen.thresholds, projection, address_mode
        )
        single_ok = single_ok and bool(row["passed"])
        single_rows.append(
            {"slot": binding.slot, "passed": row["passed"], "lift": row["logprob_lift"]}
        )
    intact_ch = _f02_chassis(
        cfg, decoder, oracle_state_from_e(intact), projection, address_mode=address_mode
    )
    intact_results = evaluate_condition(intact_ch, bindings)
    perm_ch = _f02_chassis(
        cfg, decoder, oracle_state_from_e(permuted), projection, address_mode=address_mode
    )
    perm_results = evaluate_condition(perm_ch, bindings)
    erase_ch = _f02_chassis(
        cfg, decoder, oracle_state_from_e(erased), projection, address_mode=address_mode
    )
    erase_results = evaluate_condition(erase_ch, bindings)
    rand_ch = _f02_chassis(
        cfg, decoder, oracle_state_from_e(rnd), projection, address_mode=address_mode
    )
    rand_results = evaluate_condition(rand_ch, bindings)
    wrong_ch = _f02_chassis(
        cfg, decoder, oracle_state_from_e(donor), projection, address_mode=address_mode
    )
    wrong_results = evaluate_condition(wrong_ch, bindings)
    swap_ok, swap_rows = _slot_swaps_projected(
        cfg, decoder, intact, donor, bindings, frozen.thresholds, projection, address_mode
    )
    classification = classify_interface(
        o1=o1,
        intact_results=intact_results,
        permuted_results=perm_results,
        erased_results=erase_results,
        random_results=rand_results,
        wrong_donor_results=wrong_results,
        swap_ok=swap_ok and single_ok,
        thresholds=frozen.thresholds,
    )
    return {
        "op_id": op["id"],
        "interface": op["interface"],
        "address_mode": address_mode,
        "value_scale": value_scale,
        "injection_layer": op["injection_layer"],
        "projection": op["projection"],
        "classification": classification,
        "selective_pass": classification == SELECTIVE_PASS,
        "o1": o1,
        "true_single_o1_all_passed": single_ok,
        "true_single_o1": single_rows,
        "intact_accuracy": _accuracy(intact_results),
        "permuted_accuracy": _accuracy(perm_results),
        "erased_accuracy": _accuracy(erase_results),
        "random_accuracy": _accuracy(rand_results),
        "wrong_donor_accuracy": _accuracy(wrong_results),
        "swap_ok": swap_ok,
        "swap_rows": swap_rows,
        "n_bindings": len(bindings),
    }


def _memory_fit_row(
    decoder: FrozenDecoder,
    seq_len: int,
    *,
    with_injection: bool,
    projection: StaticSharedProjection | None,
    config: ChassisConfig | None = None,
    address_mode: str = "cosine_top1_v1",
) -> dict[str, Any]:
    device = decoder.device
    row: dict[str, Any] = {
        "context_length": seq_len,
        "with_injection_hooks": with_injection,
        "use_cache": False,
        "dtype": QWEN3_8B_DTYPE_NAME,
        "successful_load": True,
        "forward_success": False,
        "cuda_oom": False,
        "cuda_oom_details": "",
        "tokens_per_sec": 0.0,
        "wall_time_s": 0.0,
        "peak_allocated_vram": 0,
        "peak_reserved_vram": 0,
    }
    try:
        _reset_peak(device)
        ids = torch.randint(0, min(1000, _vocab_size(decoder)), (1, seq_len), device=device)
        _sync(device)
        t0 = time.perf_counter()
        if with_injection:
            if projection is None or config is None:
                raise InvalidConfigError("injection-path memory fit requires config and projection")
            dummy = empty_episodic(n_slots=8, key_dim=CANONICAL_E_DIM, value_dim=CANONICAL_E_DIM)
            decoded = decoder.forward(ids[:, :1])
            dummy.keys[0] = projection.project_down(decoded.hidden[0, -1]).detach().cpu()
            dummy.values[0] = dummy.keys[0]
            dummy.occupancy[0] = 1.0
            dummy.strength[0] = 1.0
            chassis = _f02_chassis(
                config,
                decoder,
                oracle_state_from_e(dummy),
                projection,
                address_mode=address_mode,
            )
            _ = chassis.probe(ids)
        else:
            _ = decoder.forward(ids)
        _sync(device)
        wall = time.perf_counter() - t0
        peak = _peak(device)
        row.update(peak)
        row["forward_success"] = True
        row["wall_time_s"] = wall
        row["tokens_per_sec"] = float(seq_len) / wall if wall > 0 else 0.0
    except torch.cuda.OutOfMemoryError as exc:
        row["cuda_oom"] = True
        row["cuda_oom_details"] = str(exc)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def _sidecar_step(
    decoder: FrozenDecoder,
    projection: StaticSharedProjection,
    ids: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    reader: ReaderSpec,
    *,
    checkpoint: bool,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    module = decoder.module
    if checkpoint:
        enable = getattr(module, "gradient_checkpointing_enable", None)
        if callable(enable):
            enable()
    kwargs = {
        "input_ids": ids,
        "use_cache": False,
        "output_hidden_states": True,
    }
    if checkpoint:
        outputs = module(**kwargs)
        hidden_states = getattr(outputs, "last_hidden_state", None)
        if hidden_states is None:
            hidden_states = outputs.hidden_states[-1]
    else:
        with torch.no_grad():
            outputs = module(**kwargs)
        hidden_states = getattr(outputs, "last_hidden_state", None)
        if hidden_states is None:
            hidden_states = outputs.hidden_states[-1]
        hidden_states = hidden_states.detach()
    last = hidden_states[:, -1, :]
    dummy = empty_episodic(n_slots=8, key_dim=CANONICAL_E_DIM, value_dim=CANONICAL_E_DIM)
    with torch.no_grad():
        stored = projection.project_down(last.detach()).detach().cpu().reshape(-1)
    dummy.keys[0] = stored
    dummy.values[0] = stored
    dummy.occupancy[0] = 1.0
    dummy.strength[0] = 1.0
    state = oracle_state_from_e(dummy)
    decision = AlwaysUseEGovernance().decide(
        hidden_states, state, force_no_memory=False, force_memory=False
    )
    interface = ProjectedGatedResidualInterface(reader, projection)
    injected = interface.read(hidden_states, state, decision)
    logits = decoder.decode_logits(injected.hidden, allow_grad=True)
    loss = logits.float().pow(2).mean()
    loss.backward()  # type: ignore[no-untyped-call]
    assert_no_backbone_grads(module, context="d01f2_sidecar")
    optimizer.step()
    if checkpoint:
        disable = getattr(module, "gradient_checkpointing_disable", None)
        if callable(disable):
            disable()
    return loss.detach()


def measure_sidecar_backprop(
    decoder: FrozenDecoder,
    projection: StaticSharedProjection,
    seq_len: int,
    reader: ReaderSpec,
) -> dict[str, Any]:
    device = decoder.device
    trainable = StaticSharedProjection(hidden_dim=projection.hidden_dim, e_dim=projection.e_dim)
    with torch.no_grad():
        trainable.w_down.copy_(projection.w_down)
    trainable.w_down.requires_grad_(True)
    trainable.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam([trainable.w_down], lr=1e-3)
    opt_bytes = 0
    row: dict[str, Any] = {
        "context_length": seq_len,
        "use_cache": False,
        "backbone_requires_grad": False,
        "checkpoint_used": False,
        "forward_success": False,
        "backward_success": False,
        "cuda_oom": False,
        "cuda_oom_details": "",
        "forward_vram": 0,
        "backward_peak_vram": 0,
        "peak_allocated_vram": 0,
        "peak_reserved_vram": 0,
        "step_wall_time_s": 0.0,
        "tokens_per_sec": 0.0,
        "optimizer_state_footprint_bytes": opt_bytes,
        "optimizer_state_is_canonical": False,
    }
    ids = torch.randint(0, min(1000, _vocab_size(decoder)), (1, seq_len), device=device)

    def _attempt(*, checkpoint: bool) -> None:
        _reset_peak(device)
        _sync(device)
        t0 = time.perf_counter()
        _sidecar_step(decoder, trainable, ids, optimizer, reader, checkpoint=checkpoint)
        _sync(device)
        wall = time.perf_counter() - t0
        peak = _peak(device)
        row["forward_success"] = True
        row["backward_success"] = True
        row["forward_vram"] = peak["peak_allocated_vram"]
        row["backward_peak_vram"] = peak["peak_allocated_vram"]
        row["peak_allocated_vram"] = peak["peak_allocated_vram"]
        row["peak_reserved_vram"] = peak["peak_reserved_vram"]
        row["step_wall_time_s"] = wall
        row["tokens_per_sec"] = float(seq_len) / wall if wall > 0 else 0.0
        row["checkpoint_used"] = checkpoint
        opt_now = 0
        for st in optimizer.state.values():
            for val in st.values():
                if torch.is_tensor(val):
                    opt_now += int(val.numel() * val.element_size())
        row["optimizer_state_footprint_bytes"] = opt_now

    try:
        _attempt(checkpoint=False)
    except torch.cuda.OutOfMemoryError as exc:
        row["cuda_oom"] = True
        row["cuda_oom_details"] = f"ordinary_bf16: {exc}"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            _attempt(checkpoint=True)
            row["cuda_oom"] = False
            row["cuda_oom_details"] = f"ordinary_bf16_oom_then_checkpoint_ok: {exc}"
        except torch.cuda.OutOfMemoryError as exc2:
            row["cuda_oom"] = True
            row["cuda_oom_details"] = f"ordinary_and_checkpoint_oom: {exc2}"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    decoder.assert_still_frozen()
    return row


def _e_chassis(
    base: ChassisConfig,
    decoder: FrozenDecoder,
    projection: StaticSharedProjection,
    *,
    enable_cpsi: bool,
    enable_s: bool,
    freeze_e: bool,
    address_mode: str,
    value_scale: float,
) -> IntegratedChassis:
    flags = replace(
        base.flags,
        enable_E=True,
        enable_Cpsi=enable_cpsi,
        enable_S=enable_s,
        enable_admission=True,
        freeze_E_writes=freeze_e,
        freeze_S=not enable_s,
        enable_F=False,
        enable_trust_gate=False,
        enable_context_gate=False,
        enable_retention=False,
    )
    reader = replace(base.reader, interface="gated_residual", address_mode=address_mode)
    cfg = replace(base, flags=flags, reader=reader, work_package=WORK_PACKAGE)
    interface = ProjectedGatedResidualInterface(reader, projection)
    s_op = SOperatorSpec(write_init_bias=1.0)
    chassis = build_chassis(
        cfg,
        decoder=decoder,
        memory_interface=interface,
        writer_spec=WriterSpec(value_scale=value_scale),
        consolidator_spec=ConsolidatorSpec(),
        s_operator=s_op,
    )
    chassis.writer = ProjectedMatchedKVWriter(value_scale=value_scale, projection=projection)
    return chassis


def _projected_slot_swap_ok(chassis: IntegratedChassis, episode: Any) -> bool:
    if chassis.state.E is None or len(episode.probes) < 1:
        return True
    original = chassis.state.clone()
    assert original.E is not None
    occupied = [
        i
        for i in range(int(original.E.occupancy.numel()))
        if float(original.E.occupancy[i].item()) > 0.0
    ]
    if not occupied:
        return True
    baseline = _probe_episode(chassis, episode)
    donor = permute_values(original.E)
    chassis.state = substitute_slot(
        original, oracle_state_from_e(donor, work_package=WORK_PACKAGE), occupied[0]
    )
    after = _probe_episode(chassis, episode)
    chassis.state = original
    if after["n"] != baseline["n"]:
        return False
    if baseline["accuracy"] >= 1.0:
        return bool(after["accuracy"] < baseline["accuracy"])
    return True


def run_e_portability(
    chassis: IntegratedChassis,
    vocab: int,
    _thresholds: ThresholdSpec,
) -> dict[str, Any]:
    curriculum = CurriculumSpec()
    training = TrainingSpec(episodes_per_load=2, lr=0.001, aux_entropy_weight=0.05)
    dev = iter_dev_episodes(curriculum, vocab_size=vocab, seed=0, episodes_per_load=2)
    hold = iter_holdout_episodes(curriculum, vocab_size=vocab, n_per_load=1)
    assert_dev_holdout_disjoint(dev, hold)
    params = list(chassis.router.parameters())
    optimizer = torch.optim.Adam(params, lr=training.lr) if params else None
    unique: set[int] = set()
    for episode in dev:
        writes = _run_episode_writes(
            chassis, episode, train_router=True, optimizer=optimizer, entropy_weight=0.05
        )
        unique.update(int(r["selected_slot"]) for r in writes if int(r["selected_slot"]) >= 0)
    hold_rows: list[dict[str, Any]] = []
    swap_ok = True
    by_load: dict[int, float] = {}
    for episode in hold:
        _run_episode_writes(
            chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        probed = _probe_episode(chassis, episode)
        hold_rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "accuracy": probed["accuracy"],
            }
        )
        by_load[episode.n_bindings] = probed["accuracy"]
        swap_ok = swap_ok and _projected_slot_swap_ok(chassis, episode)
        null_state = chassis.state.clone()
        if null_state.E is not None:
            chassis.state = oracle_state_from_e(erase_bank(null_state.E), work_package=WORK_PACKAGE)
        null_acc = _probe_episode(chassis, episode)["accuracy"]
        chassis.state = null_state
        hold_rows[-1]["null_accuracy"] = null_acc
        if null_state.E is not None:
            chassis.state = oracle_state_from_e(
                permute_values(null_state.E), work_package=WORK_PACKAGE
            )
        hold_rows[-1]["wrong_donor_accuracy"] = _probe_episode(chassis, episode)["accuracy"]
        chassis.state = null_state
    accs = [float(r["accuracy"]) for r in hold_rows]
    nulls = [float(r.get("null_accuracy", 0.0)) for r in hold_rows]
    hold_acc = sum(accs) / float(len(accs) or 1)
    null_acc = sum(nulls) / float(len(nulls) or 1)
    unique_frac = len(unique) / float(CANONICAL_N_SLOTS)
    passed = (
        hold_acc >= WRITER_MIN_HOLDOUT and hold_acc > null_acc and swap_ok and unique_frac >= 0.25
    )
    return {
        "passed": passed,
        "holdout_accuracy": hold_acc,
        "null_accuracy": null_acc,
        "swap_ok": swap_ok,
        "unique_frac": unique_frac,
        "loads": sorted(by_load),
        "accuracy_by_load": {str(k): v for k, v in sorted(by_load.items())},
        "holdout_rows": hold_rows,
        "trainable_router_params": sum(p.numel() for p in chassis.router.parameters()),
    }


def run_cpsi_portability(
    chassis: IntegratedChassis, vocab: int, thresholds: ThresholdSpec
) -> dict[str, Any]:
    curriculum = CurriculumSpec(
        include_revision=True,
        include_conflict=True,
        include_delayed_correction=True,
        include_partial_cue_update=True,
        include_exception=True,
    )
    hold = iter_revision_holdout_episodes(curriculum, vocab_size=vocab, n_per_variant=1)
    learned_rows = [run_revision_episode(chassis, ep) for ep in hold[:8]]
    learned_acc = sum(float(r["accuracy"]) for r in learned_rows) / float(len(learned_rows) or 1)
    chassis.lesion_cpsi_to_raw_commit()
    raw_rows = [run_revision_episode(chassis, ep) for ep in hold[:8]]
    raw_acc = sum(float(r["accuracy"]) for r in raw_rows) / float(len(raw_rows) or 1)
    lift = learned_acc - raw_acc
    locality = all(all(bool(w.get("sanitation", True)) for w in r["writes"]) for r in learned_rows)
    snap = g01_d01f2_dir() / "cpsi_restore_snapshot"
    save_state(chassis.state, snap)
    restored = load_state(snap)
    restore_ok = restored.present() == chassis.state.present()
    passed = (
        learned_acc >= thresholds.revision_min_accuracy
        and lift >= thresholds.revision_min_lift_vs_raw
        and locality
        and restore_ok
    )
    return {
        "passed": passed,
        "learned_revision_accuracy": learned_acc,
        "raw_commit_accuracy": raw_acc,
        "lift_vs_raw": lift,
        "untouched_slot_locality": locality,
        "serialization_restore_ok": restore_ok,
        "raw_commit_control": True,
        "accepted_boundary": True,
        "n_holdout_eval": len(learned_rows),
    }


def run_s_portability(
    chassis: IntegratedChassis, vocab: int, thresholds: ThresholdSpec
) -> dict[str, Any]:
    ctx_spec = ContextCurriculumSpec()
    assert_context_dev_holdout_disjoint(ctx_spec)
    dev = iter_context_dev_episodes(ctx_spec, vocab_size=vocab, seed=0)
    hold = iter_context_holdout_episodes(ctx_spec, vocab_size=vocab)
    if not isinstance(chassis.context, GDN2ContextState):
        return {
            "passed": False,
            "blocking_regression": True,
            "reason": "GDN2ContextState not instantiated",
            "s_dim": CANONICAL_S_DIM,
        }
    if chassis.context.state_dim != CANONICAL_S_DIM:
        return {
            "passed": False,
            "blocking_regression": True,
            "reason": "canonical S dim changed",
            "s_dim": chassis.context.state_dim,
        }
    _train_s(chassis, dev, lr=0.003, n_epochs=20, seed=0)
    readout = _readout_rows(chassis, hold)
    readout_acc = sum(int(r["correct"]) for r in readout) / float(len(readout) or 1)
    donors = _donor_rows(chassis, hold)
    valid = [r for r in donors if str(r["kind"]).startswith("valid_")]
    sham = [r for r in donors if str(r["kind"]).startswith("sham")]
    donor_acc = sum(int(r["correct"]) for r in valid) / float(len(valid) or 1)
    sham_acc = sum(int(r["correct"]) for r in sham) / float(len(sham) or 1)
    e_hash_ok = all(int(r["e_hash_unchanged"]) == 1 for r in donors)
    squal = classify_squal(
        readout_acc=readout_acc,
        donor_acc=donor_acc,
        sham_acc=sham_acc,
        e_hash_ok=e_hash_ok,
        thresholds=thresholds,
    )
    blocking = chassis.context.state_dim != CANONICAL_S_DIM
    return {
        "passed": squal == "SQUAL_PASS",
        "blocking_regression": blocking,
        "squal": squal,
        "s_dim": chassis.context.state_dim,
        "readout_accuracy": readout_acc,
        "valid_donor_accuracy": donor_acc,
        "sham_accuracy": sham_acc,
        "e_hash_unchanged": e_hash_ok,
        "causal_governance_contribution_claimed": False,
        "s_usable_at_canonical_size": True,
    }


def _projected_compact_bytes() -> dict[str, int]:
    return prospective_tensor_bytes(
        n_slots=CANONICAL_N_SLOTS,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
        s_dim=CANONICAL_S_DIM,
        kv_dtype=torch.bfloat16,
        context_dim=32,
        context_dtype=torch.bfloat16,
    )


def run_g01_d01f2(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_feasibility_branch()
    assert_firewalls()
    out = g01_d01f2_dir()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    frozen = load_frozen_reader_config(config_path())
    if frozen.chassis.backbone.kind != KIND_QWEN3_8B:
        raise InvalidConfigError("feasibility YAML must pin kind qwen3_8b")
    if frozen.chassis.episodic.key_dim != CANONICAL_E_DIM:
        raise InvalidConfigError("canonical E dim must remain 1024")
    if frozen.chassis.context.hidden_dim != CANONICAL_S_DIM:
        raise InvalidConfigError("canonical S dim must remain 32")

    preregistration = {
        "work_package": WORK_PACKAGE,
        "feasibility_only": True,
        "trained_fevg": False,
        "migrated_canonical_g01": False,
        "schema_0_3_installed": False,
        "opened_61000": False,
        "evaluated_63000": False,
        "froze_c01": False,
        "implemented_f12": False,
        "enable_F": False,
        "learned_f07": False,
        "p_sep": False,
        "preregistered_reader_ops": list(PREREGISTERED_READER_OPS),
        "n_reader_ops": len(PREREGISTERED_READER_OPS),
        "ops_frozen_before_f02_inspection": True,
        "classification_tree_frozen_before_results": True,
        "s_blocking_regression_definition": (
            "Cannot instantiate existing S at canonical dim 32, or S inflates "
            "canonical S bytes, or S introduces a hidden trajectory carrier."
        ),
        "s_qualification_failure_is_not_a_new_class": True,
        "candidate_minimum_tested_trap_capable_scale": "8B",
        "does_not_claim_8b_is_true_minimum": True,
        "preserved_canonical_memtrap": PRESERVED_MEMTRAP,
        "current_blocker": "CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP",
        "branch": identity,
    }
    write_json(out / "registration.json", preregistration)

    semantics_raw = tokenizer_and_generation_semantics()
    serving_unresolved = True
    serving = {
        **semantics_raw,
        "status": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
        "reason": (
            "Remote OpenRouter qwen/qwen3-8b MemTrap used temperature 0 and max_tokens 3000 "
            "with unknown provider thinking flag. Local generation_config samples at "
            "temperature 0.6. Scientific RESA F02 uses raw next-token logits without a "
            "chat template (matching 0.6B F02), not chat-template thinking generation. "
            "Exact serving parity with the remote 8B capability result is therefore "
            "unresolved. Hardware feasibility continues."
        ),
        "qwen3_thinking_applicable": True,
        "enable_thinking_setting_used": "not_applied_scientific_raw_forward",
        "do_not_silently_change_serving_semantics": True,
    }
    write_json(out / "serving_semantics.json", serving)

    model_pin = {
        **pin_payload(),
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "attention_implementation": QWEN3_8B_ATTN_IMPLEMENTATION,
        "dtype": QWEN3_8B_DTYPE_NAME,
        "chat_template_present": serving["chat_template_present"],
    }
    write_json(out / "model_pin.json", model_pin)

    decoder = build_qwen3_8b(frozen.chassis.backbone)
    decoder.assert_still_frozen()
    if decoder.hidden_dim() != QWEN3_8B_HIDDEN:
        raise InvalidConfigError("loaded hidden dim is not 4096")

    unembed = decoder.unembedding_weight()
    projection = pca_tied_projection(unembed, e_dim=CANONICAL_E_DIM, seed=0)
    projection.to(device=decoder.device)

    mem_rows: list[dict[str, Any]] = []
    for seq in INFERENCE_CTX:
        mem_rows.append(
            _memory_fit_row(
                decoder, seq, with_injection=False, projection=None, config=frozen.chassis
            )
        )
        mem_rows.append(
            _memory_fit_row(
                decoder,
                seq,
                with_injection=True,
                projection=projection,
                config=frozen.chassis,
                address_mode=str(frozen.chassis.reader.address_mode),
            )
        )
    _write_csv(out / "local_memory_fit.csv", mem_rows)
    inference_ok = all(bool(r["forward_success"]) and not bool(r["cuda_oom"]) for r in mem_rows)

    sidecar_rows = [
        measure_sidecar_backprop(decoder, projection, seq, frozen.chassis.reader)
        for seq in SIDECAR_CTX
    ]
    _write_csv(out / "sidecar_backprop_fit.csv", sidecar_rows)
    sidecar_ok = all(bool(r["backward_success"]) and not bool(r["cuda_oom"]) for r in sidecar_rows)

    compact = _projected_compact_bytes()
    live_state = empty_state(work_package=WORK_PACKAGE)
    live_state.E = empty_episodic(
        n_slots=CANONICAL_N_SLOTS, key_dim=CANONICAL_E_DIM, value_dim=CANONICAL_E_DIM
    )
    live_state.S = empty_context(hidden_dim=CANONICAL_S_DIM)
    census = census_state(live_state)
    e_hidden_copy_bytes = 2 * CANONICAL_N_SLOTS * QWEN3_8B_HIDDEN * 4
    if census.logical_bytes_by_class["E"] == e_hidden_copy_bytes:
        raise InvalidConfigError("trajectory E must not become a hidden-size copy")

    f02_payload: dict[str, Any] = {"ran": False, "reason": "pending", "ops": []}
    e_payload: dict[str, Any] = {"ran": False, "reason": "pending"}
    cpsi_payload: dict[str, Any] = {"ran": False, "reason": "pending"}
    s_payload: dict[str, Any] = {"ran": False, "reason": "pending"}
    f02_selective = False
    e_ok: bool | None = None
    cpsi_ok: bool | None = None
    s_blocking = False
    selected_op: dict[str, Any] | None = None
    hidden_carrier = False
    peak_vram = max((int(r["peak_allocated_vram"]) for r in mem_rows + sidecar_rows), default=0)
    capability_oom = False

    if not inference_ok or not sidecar_ok:
        f02_payload = {"ran": False, "reason": CLASS_B, "ops": []}
        e_payload = {"ran": False, "reason": "stopped_before_capability_porting"}
        cpsi_payload = {"ran": False, "reason": "stopped_before_capability_porting"}
        s_payload = {"ran": False, "reason": "stopped_before_capability_porting"}
    else:
        try:
            op_results = [
                qualify_projected_op(frozen, decoder, projection, dict(op))
                for op in PREREGISTERED_READER_OPS
            ]
        except torch.cuda.OutOfMemoryError as exc:
            capability_oom = True
            op_results = []
            f02_payload = {"ran": False, "reason": CLASS_B, "cuda_oom": str(exc), "ops": []}
            e_payload = {"ran": False, "reason": "stopped_before_capability_porting"}
            cpsi_payload = {"ran": False, "reason": "stopped_before_capability_porting"}
            s_payload = {"ran": False, "reason": "stopped_before_capability_porting"}
            passing: list[dict[str, Any]] = []
        else:
            passing = [r for r in op_results if r["selective_pass"]]
            f02_selective = bool(passing)
            selected_op = passing[0] if passing else None
            f02_payload = {
                "ran": True,
                "selective_pass": f02_selective,
                "selected_op": selected_op,
                "ops": op_results,
                "n_ops_preregistered": 3,
                "broad_search": False,
            }
            if not f02_selective:
                e_payload = {"ran": False, "reason": CLASS_C}
                cpsi_payload = {"ran": False, "reason": CLASS_C}
                s_payload = {"ran": False, "reason": CLASS_C}
            else:
                try:
                    op = selected_op or dict(PREREGISTERED_READER_OPS[0])
                    chassis = _e_chassis(
                        frozen.chassis,
                        decoder,
                        projection,
                        enable_cpsi=False,
                        enable_s=False,
                        freeze_e=False,
                        address_mode=str(op["address_mode"]),
                        value_scale=float(op["value_scale"]),
                    )
                    e_payload = run_e_portability(
                        chassis, frozen.chassis.backbone.vocab_size, frozen.thresholds
                    )
                    e_ok = bool(e_payload["passed"])
                    scan = chassis.hidden_carrier_scan()
                    hidden_carrier = bool(scan)
                    if not e_ok:
                        cpsi_payload = {"ran": False, "reason": CLASS_D}
                        s_payload = {"ran": False, "reason": CLASS_D}
                    else:
                        cpsi_chassis = _e_chassis(
                            frozen.chassis,
                            decoder,
                            projection,
                            enable_cpsi=True,
                            enable_s=False,
                            freeze_e=False,
                            address_mode=str(op["address_mode"]),
                            value_scale=float(op["value_scale"]),
                        )
                        cpsi_router = cpsi_chassis.router
                        src_router = chassis.router
                        if isinstance(cpsi_router, IndependentScoreTopKRouter) and isinstance(
                            src_router, IndependentScoreTopKRouter
                        ):
                            cpsi_router.load_state_dict(src_router.state_dict())
                            cpsi_chassis.freeze_router()
                        if isinstance(cpsi_chassis.consolidator, LearnedBoundaryConsolidator):
                            params = list(cpsi_chassis.consolidator.parameters())
                            opt = torch.optim.Adam(params, lr=0.001) if params else None
                            rev_dev = iter_revision_dev_episodes(
                                CurriculumSpec(
                                    include_revision=True,
                                    include_conflict=True,
                                    include_delayed_correction=True,
                                    include_partial_cue_update=True,
                                    include_exception=True,
                                ),
                                vocab_size=frozen.chassis.backbone.vocab_size,
                                seed=0,
                                episodes_per_load=1,
                            )
                            for ep in rev_dev:
                                run_revision_episode(
                                    cpsi_chassis, ep, optimizer=opt, gate_weight=1.0
                                )
                        cpsi_payload = run_cpsi_portability(
                            cpsi_chassis, frozen.chassis.backbone.vocab_size, frozen.thresholds
                        )
                        cpsi_ok = bool(cpsi_payload["passed"])
                        hidden_carrier = hidden_carrier or bool(cpsi_chassis.hidden_carrier_scan())
                        if not cpsi_ok:
                            s_payload = {"ran": False, "reason": CLASS_E}
                        else:
                            s_chassis = _e_chassis(
                                frozen.chassis,
                                decoder,
                                projection,
                                enable_cpsi=True,
                                enable_s=True,
                                freeze_e=True,
                                address_mode=str(op["address_mode"]),
                                value_scale=float(op["value_scale"]),
                            )
                            s_router = s_chassis.router
                            cpsi_router_s = cpsi_chassis.router
                            if isinstance(s_router, IndependentScoreTopKRouter) and isinstance(
                                cpsi_router_s, IndependentScoreTopKRouter
                            ):
                                s_router.load_state_dict(cpsi_router_s.state_dict())
                                s_chassis.freeze_router()
                            if isinstance(
                                s_chassis.consolidator, LearnedBoundaryConsolidator
                            ) and isinstance(
                                cpsi_chassis.consolidator, LearnedBoundaryConsolidator
                            ):
                                s_chassis.consolidator.load_state_dict(
                                    cpsi_chassis.consolidator.state_dict()
                                )
                            s_payload = run_s_portability(
                                s_chassis, frozen.chassis.backbone.vocab_size, frozen.thresholds
                            )
                            s_blocking = bool(s_payload.get("blocking_regression"))
                            hidden_carrier = hidden_carrier or bool(s_chassis.hidden_carrier_scan())
                except torch.cuda.OutOfMemoryError as exc:
                    capability_oom = True
                    oom: dict[str, Any] = {
                        "ran": False,
                        "reason": CLASS_B,
                        "cuda_oom": str(exc),
                    }
                    if not bool(e_payload.get("ran")):
                        e_payload = oom
                    if not bool(cpsi_payload.get("ran")):
                        cpsi_payload = oom
                    if not bool(s_payload.get("ran")):
                        s_payload = oom

    write_json(out / "f02_oracle_qualification.json", f02_payload)
    write_json(out / "e_portability.json", e_payload)
    write_json(out / "cpsi_portability.json", cpsi_payload)
    write_json(out / "s_portability.json", s_payload)

    counts = decoder.parameter_counts()
    state_census = {
        "schema_version_live_not_installed_here": SCHEMA_VERSION,
        "do_not_install_schema_0_3": True,
        "canonical_n_slots": CANONICAL_N_SLOTS,
        "canonical_e_dim": CANONICAL_E_DIM,
        "canonical_s_dim": CANONICAL_S_DIM,
        "backbone_hidden_dim": QWEN3_8B_HIDDEN,
        "static_projection": projection.as_census(),
        "trajectory_logical_bytes": census.as_dict(),
        "projected_compact_bf16": compact,
        "projected_compact_total": compact["total_logical_bytes"],
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "compact_under_ceiling": compact["total_logical_bytes"] <= HARD_CEILING_BYTES,
        "live_float32_e_s_bytes": census.total_logical_bytes,
        "would_be_hidden_size_e_bytes": e_hidden_copy_bytes,
        "hidden_size_copy_rejected": True,
    }
    write_json(out / "state_census.json", state_census)

    hidden_audit = {
        "hidden_carrier_scan": "FAIL" if hidden_carrier else "PASS_declared_only",
        "hidden_carrier_found": hidden_carrier,
        "f": 0,
        "r_state": 0,
        "optimizer_excluded_from_canonical": True,
        "decoder_kv_transient": True,
        "token_history_transient": True,
        "p_w_transient": True,
        "static_projection_not_canonical": True,
        "no_61000": True,
        "no_63000": True,
    }
    write_json(out / "hidden_carrier_audit.json", hidden_audit)

    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    primary = classify_feasibility(
        inference_ok=inference_ok,
        sidecar_ok=sidecar_ok and not capability_oom,
        f02_selective=f02_selective,
        e_ok=e_ok,
        cpsi_ok=cpsi_ok,
        s_blocking=s_blocking,
        carrier_bytes=int(compact["total_logical_bytes"]),
        hidden_carrier=hidden_carrier,
        serving_unresolved=serving_unresolved,
    )
    classification = {
        "primary_result": primary,
        "allowed_classes": [
            CLASS_A,
            CLASS_A_UNRESOLVED,
            CLASS_B,
            CLASS_C,
            CLASS_D,
            CLASS_E,
            CLASS_F,
            CLASS_G,
        ],
        "inference_ok": inference_ok,
        "sidecar_ok": sidecar_ok,
        "f02_selective_pass": f02_selective,
        "e_ok": e_ok,
        "cpsi_ok": cpsi_ok,
        "s_blocking_regression": s_blocking,
        "s_qualification": s_payload.get("squal") if isinstance(s_payload, dict) else None,
        "projected_compact_bytes": compact["total_logical_bytes"],
        "hidden_carrier": hidden_carrier,
        "serving_semantics": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
        "does_not_migrate": True,
        "does_not_train_fevg": True,
        "does_not_install_live_compact_schema": True,
        "preserved_memtrap": PRESERVED_MEMTRAP,
        "candidate_minimum_tested_trap_capable_scale": "8B",
        "current_scientific_blocker": (
            "CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP"
        ),
    }
    write_json(out / "scientific_classification.json", classification)

    next_stage = {
        "pass_authorizes": (
            "external review to consider a SEPARATE RESA-8B migration / requalification branch"
        ),
        "pass_does_not_migrate": True,
        "pass_does_not_train_fevg": True,
        "no_06b_evidence_relabeled_as_8b": True,
        "ready_to_migrate": primary in {CLASS_A, CLASS_A_UNRESOLVED},
        "primary_result": primary,
    }
    write_json(out / "next_stage_readiness.json", next_stage)

    resource = {
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "charged_usd_not_estimated": True,
        "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_8_12_reconciliation_already_recorded": True,
        "new_accounting_reconciliation": False,
        "openrouter_required": False,
        "peak_vram_bytes": peak_vram,
        "gpu_name": model_pin["gpu_name"],
        "hard_stop_usd": HARD_STOP_USD,
        "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
    }
    write_json(out / "resource_profile.json", resource)

    summary = {
        "work_package": WORK_PACKAGE,
        "branch": identity["branch"],
        "primary_result": primary,
        "inference_ok": inference_ok,
        "sidecar_ok": sidecar_ok,
        "f02_selective_pass": f02_selective,
        "selected_op": None if selected_op is None else selected_op.get("op_id"),
        "e_ok": e_ok,
        "cpsi_ok": cpsi_ok,
        "s_blocking_regression": s_blocking,
        "projected_compact_bytes": compact["total_logical_bytes"],
        "serving_semantics": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
        "trained_fevg": False,
        "migrated": False,
        "schema_0_3_installed": False,
        "opened_61000": False,
        "evaluated_63000": False,
        "f12_implemented": False,
        "r_state": 0,
        "enable_F": False,
        "p_sep": False,
        "backbone_frozen_count": counts["frozen"],
        "backbone_trainable_count": counts["trainable"],
        "accelerator_hours": hours,
        "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
    }
    write_json(out / "summary.json", summary)

    records = [file_record(out / name, git_tracked=True) for name in REQUIRED_ARTIFACTS[:-1]]
    write_manifest(
        out / "manifest.json",
        records,
        work_package=WORK_PACKAGE,
        status=primary,
        trained_fevg=False,
    )
    if persist_ledger:
        quote = load_provider_quote()
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description="G01-D01F2 local Qwen3-8B feasibility; USD not estimated",
                accelerator_hours=hours,
                peak_vram_bytes=peak_vram,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "classification": classification}


def main() -> int:
    payload = run_g01_d01f2()
    print(
        json.dumps(
            {"ok": True, "primary_result": payload["summary"]["primary_result"]},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
