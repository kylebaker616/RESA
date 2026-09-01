"""G01-D01F2-R01: Qwen3-8B compact value-projection reader repair qualification.

F02 reader repair qualification only. Does not train E/FEVG, migrate RESA,
install schema 0.3, activate P_sep/F/learned F07, open 61000, evaluate 63000,
freeze C01, or implement F12.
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
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.projected_reader import (
    DualProjectedGatedResidualInterface,
    build_dual_projected_oracle_episodic,
)
from pom_resa_full.backbone.qwen3_8b import (
    KIND_QWEN3_8B,
    QWEN3_8B_HIDDEN,
    build_qwen3_8b,
    pin_payload,
)
from pom_resa_full.backbone.read_interfaces import GatedResidualInterface, cosine_matrix
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    CANONICAL_N_SLOTS,
    CANONICAL_S_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    SIGN_CONVENTION,
    SORTING_CONVENTION,
    SVD_ALGORITHM,
    StaticSharedProjection,
    load_static_projection_npy,
    pca_tied_projection,
    save_static_projection_npy,
    svd_last_mlp_tied_canonical,
    tensor_sha256,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import ChassisConfig, ThresholdSpec, load_frozen_reader_config
from pom_resa_full.errors import InvalidConfigError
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
    donor_answer_for,
    evaluate_condition,
    probe_binding,
)
from pom_resa_full.eval.qwen3_8b_reader_autopsy import (
    SCALE_CONVENTION,
    SEALED_ENCODE_VALUE_SCALE,
    CorrectSlotBypassProjectedInterface,
    last_mlp_down_proj_weight,
    native_single_slot_bank,
)
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    GOVERNING_SEED_OFFSET,
    N_BINDINGS,
    N_SANITY_TOKENS,
    R01_HOLDOUT_NAMESPACE,
    REPLICATE_REQUIRED_CORROBORATION,
    REPLICATE_ROLE,
    REPLICATE_SEED_OFFSET,
    SANITY_SEED_OFFSET,
    build_bindings,
    eligible_token_ids,
    freeze_generator_registration,
    historical_f02_dev_tokens,
    load_r01_holdout_bindings,
    overlap_with_historical,
    r01_seed,
    rng_from_seed_hex,
    write_holdout_fixture,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    CLASS_C as D01F2_CLASS_C,
)
from pom_resa_full.g01_d01f2 import (
    D01F1_002_EVIDENCE_COMMIT,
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
from pom_resa_full.g01_d01f2_d01 import (
    D01F2_EVIDENCE_COMMIT,
    D01F2_REPORT_COMMIT,
    snapshot_d01f2_artifacts,
)
from pom_resa_full.g01_d01f2_d01 import (
    DIR_NAME as D01F2_D01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_d01 import (
    REQUIRED_ARTIFACTS as D01F2_D01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.interventions.restore import compare_logits, write_restore_snapshot
from pom_resa_full.interventions.runtime import make_intervention_id
from pom_resa_full.interventions.slot_swap import substitute_slot
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import empty_context, empty_episodic, empty_state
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

WORK_PACKAGE = "G01-D01F2-R01"
DIR_NAME = "G01_D01F2_R01_8B_Projection_Repair"
D01F2_D01_EVIDENCE_COMMIT = "5d0311d32e8482ceee369294347e919325048144"
D01F2_D01_REPORT_SUBJECT = "docs(G01-D01F2-D01): record 8B reader autopsy"
SOURCE_TENSOR_NAME = "model.layers.35.mlp.down_proj.weight"
ALT_B_NPY = "alt_b_w_down.npy"
PCA_NPY = "pca_key_w_down.npy"

CLASS_A = "8B_READER_SELECTIVE_PASS_ALT_B"
CLASS_B = "INVALID_FRESH_HOLDOUT_FOR_8B_F02"
CLASS_C = "ALT_B_VALUE_PROJECTION_NOT_GENERALIZED"
CLASS_D = "MULTISLOT_VALUE_PATH_FAILURE"
CLASS_E = "8B_ADDRESSABILITY_FAILURE_AFTER_ALT_B"
CLASS_F = "8B_READER_NONSELECTIVE_USE_ALT_B"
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
    "static_projection_manifest.json",
    "fresh_holdout_manifest.json",
    "projection_global_sanity.json",
    "native_o1.csv",
    "projected_o1.csv",
    "correct_slot_bypass.csv",
    "address_score_matrix.csv",
    "full_reader_controls.csv",
    "slot_interventions.csv",
    "restore_replay.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_feasibility.yaml"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_d01f2_d01_report_commit() -> str:
    log = _git(
        "log",
        "--format=%H%x09%s",
        "--reverse",
        f"{D01F2_D01_EVIDENCE_COMMIT}..HEAD",
    )
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == D01F2_D01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != D01F2_D01_EVIDENCE_COMMIT:
                raise InvalidConfigError("D01F2-D01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("D01F2-D01 report commit not found above the evidence parent")


def assert_repair_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != FEASIBILITY_BRANCH:
        raise InvalidConfigError(f"expected {FEASIBILITY_BRANCH}, found {branch}")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    if _git("rev-parse", D01F2_EVIDENCE_COMMIT) != D01F2_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F2 evidence commit missing")
    if _git("rev-parse", D01F2_D01_EVIDENCE_COMMIT) != D01F2_D01_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F2-D01 evidence commit missing")
    d01f2_parent = _git("rev-parse", f"{D01F2_REPORT_COMMIT}^")
    if d01f2_parent != D01F2_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F2 report commit must have evidence parent edd1cb6")
    report = discover_d01f2_d01_report_commit()
    f1_parent = _git("rev-parse", f"{D01F1_002_REPORT_COMMIT}^")
    if f1_parent != D01F1_002_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F1-002 evidence parent drifted")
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
        "d01f2_d01_report_commit": report,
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


def snapshot_dir_artifacts(
    directory: Path, required: tuple[str, ...], *, primary_path: str, expected_primary: str
) -> dict[str, Any]:
    classification = json.loads((directory / primary_path).read_text(encoding="utf-8"))
    primary = classification.get("primary_result", classification.get("primary"))
    if primary != expected_primary:
        raise InvalidConfigError(
            f"{directory.name} primary must be {expected_primary}, found {primary!r}"
        )
    files: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for name in required:
        path = directory / name
        if not path.is_file():
            raise InvalidConfigError(f"missing sealed artifact {directory.name}/{name}")
        digest = sha256_file(path)
        hashes[name] = digest
        files.append({"name": name, "bytes": path.stat().st_size, "sha256": digest})
    return {
        "primary": primary,
        "dir": str(directory),
        "files": files,
        "sha256_by_name": hashes,
    }


def snapshot_d01f2_d01_artifacts() -> dict[str, Any]:
    return snapshot_dir_artifacts(
        artifacts_dir() / D01F2_D01_DIR_NAME,
        D01F2_D01_REQUIRED_ARTIFACTS,
        primary_path="scientific_localization.json",
        expected_primary="PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE",
    )


def verify_sealed(snapshot: dict[str, Any], required: tuple[str, ...], directory: Path) -> None:
    hashes: dict[str, str] = {}
    for name in required:
        hashes[name] = sha256_file(directory / name)
    if hashes != snapshot["sha256_by_name"]:
        raise InvalidConfigError(f"{directory.name} artifacts mutated during G01-D01F2-R01")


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


def skipped_rows(reason: str) -> list[dict[str, Any]]:
    return [{"ran": False, "reason": reason}]


def _reader_spec(config: ChassisConfig) -> Any:
    return replace(
        config.reader,
        interface="gated_residual",
        address_mode="cosine_top1_v1",
        injection_layer=-1,
        gating="fixed_one",
        gate=1.0,
    )


def _flags(config: ChassisConfig) -> Any:
    return replace(
        config.flags,
        enable_E=False,
        enable_Cpsi=False,
        enable_S=False,
        enable_F=False,
        freeze_E_writes=True,
        enable_trust_gate=False,
        enable_context_gate=False,
    )


def _diag_chassis(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    state: Any,
    *,
    key_dim: int,
    value_dim: int,
    n_slots: int,
    memory_interface: Any,
) -> IntegratedChassis:
    reader = _reader_spec(config)
    episodic = replace(config.episodic, n_slots=n_slots, key_dim=key_dim, value_dim=value_dim)
    cfg = replace(
        config,
        reader=reader,
        flags=_flags(config),
        episodic=episodic,
        work_package=WORK_PACKAGE,
    )
    return build_chassis(cfg, decoder=decoder, state=state, memory_interface=memory_interface)


def _o1_pair(
    chassis_mem: IntegratedChassis,
    chassis_none: IntegratedChassis,
    binding: OracleBinding,
    thresholds: ThresholdSpec,
) -> dict[str, Any]:
    chassis_none.apply_intervention("force-no-memory", scope="d01f2-r01")
    with_mem = probe_binding(chassis_mem, binding)
    without = probe_binding(chassis_none, binding)
    lift = with_mem.logprob_target - without.logprob_target
    passed = True
    if thresholds.o1_require_argmax and not with_mem.correct:
        passed = False
    if lift < thresholds.o1_min_logprob_lift:
        passed = False
    return {
        "binding_id": binding.id,
        "slot": binding.slot,
        "cue_token": binding.cue_token,
        "answer_token": binding.answer_token,
        "passed": int(passed),
        "with_memory_correct": int(with_mem.correct),
        "with_memory_predicted": with_mem.predicted_id,
        "without_memory_predicted": without.predicted_id,
        "force_no_memory_predicted": without.predicted_id,
        "logprob_lift": lift,
        "with_memory_logprob": with_mem.logprob_target,
        "without_memory_logprob": without.logprob_target,
        "o1_min_logprob_lift": thresholds.o1_min_logprob_lift,
        "o1_require_argmax": int(thresholds.o1_require_argmax),
        "force_no_memory_id": chassis_none.runtime.intervention_id,
    }


def classify_repair(
    *,
    hidden_carrier: bool,
    restore_ok: bool | None,
    compact_ok: bool,
    native_o1: bool | None,
    alt_b_o1: bool | None,
    bypass: bool | None,
    address_rank: bool | None,
    intact_argmax: bool | None,
    selective: bool | None,
) -> str:
    """Preregistered decision tree. Do not invent a class after scores."""
    if hidden_carrier or restore_ok is False or not compact_ok:
        return CLASS_G
    if native_o1 is False:
        return CLASS_B
    if alt_b_o1 is False:
        return CLASS_C
    if bypass is False:
        return CLASS_D
    if address_rank is False:
        return CLASS_E
    if intact_argmax is False or selective is False:
        return CLASS_F
    if (
        native_o1 is True
        and alt_b_o1 is True
        and bypass is True
        and address_rank is True
        and intact_argmax is True
        and selective is True
        and restore_ok is True
        and compact_ok
        and not hidden_carrier
    ):
        return CLASS_A
    return CLASS_G


def next_stage_for(primary: str) -> dict[str, Any]:
    authorizes_review = primary == CLASS_A
    return {
        "primary": primary,
        "f02_selective_pass": primary == CLASS_A,
        "authorizes_e_writer_portability_review": authorizes_review,
        "authorizes_e_training_in_this_run": False,
        "authorizes_backbone_migration": False,
        "authorizes_fevg": False,
        "authorizes_c01": False,
        "authorizes_f12": False,
        "install_schema_0_3": False,
        "ready_for_next_work_package": False,
        "does_not_train_e": True,
        "does_not_migrate": True,
        "does_not_train_fevg": True,
    }


def _qwen3_8b_tokenizer() -> Any:
    from transformers import AutoTokenizer

    from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_MODEL_ID, QWEN3_8B_TOKENIZER_REVISION

    return AutoTokenizer.from_pretrained(
        QWEN3_8B_MODEL_ID,
        revision=QWEN3_8B_TOKENIZER_REVISION,
        local_files_only=True,
    )


def dual_interface(
    spec: Any, key_proj: StaticSharedProjection, value_proj: StaticSharedProjection
) -> DualProjectedGatedResidualInterface:
    return DualProjectedGatedResidualInterface(spec, key_proj, value_proj)


def run_projection_reload_worker(
    *,
    alt_b_path: Path,
    pca_path: Path,
    out_dir_path: Path,
    expected_alt_b: str,
    expected_pca: str,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    result = {
        "pid": os.getpid(),
        "alt_b_sha256": alt_b.w_down_sha256(),
        "pca_sha256": pca.w_down_sha256(),
        "alt_b_file_sha256": sha256_file(alt_b_path),
        "pca_file_sha256": sha256_file(pca_path),
        "alt_b_match": alt_b.w_down_sha256() == expected_alt_b,
        "pca_match": pca.w_down_sha256() == expected_pca,
        "canonical_state": False,
    }
    write_json(out_dir_path / "worker_result.json", result)
    return result


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen_reader_config(config_path())
    decoder = build_qwen3_8b(frozen.chassis.backbone)
    decoder.assert_still_frozen()
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    state = load_state(snapshot)
    if state.E is None:
        raise InvalidConfigError("restore snapshot missing E")
    if int(state.E.keys.shape[-1]) != CANONICAL_E_DIM:
        raise InvalidConfigError("restored keys are not canonical 1024-d")
    spec = _reader_spec(frozen.chassis)
    interface = dual_interface(spec, pca, alt_b)
    chassis = _diag_chassis(
        frozen.chassis,
        decoder,
        state,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
        n_slots=int(state.E.keys.shape[0]),
        memory_interface=interface,
    )
    input_ids = torch.load(snapshot / "input_ids.pt", map_location="cpu", weights_only=True)
    logits = chassis.probe(input_ids)
    torch.save(logits.detach().cpu(), out_dir_path / "logits.pt")
    o2_predictions: list[int] = []
    cues_path = snapshot / "o2_cues.pt"
    if cues_path.is_file():
        cues = torch.load(cues_path, map_location="cpu", weights_only=True)
        for row in cues:
            ids = row.view(1, -1)
            pred = int(chassis.probe(ids)[0, -1].float().argmax().item())
            o2_predictions.append(pred)
    hidden = chassis.hidden_carrier_scan()
    result = {
        "pid": os.getpid(),
        "restored_state_hash": hash_state(chassis.state),
        "hidden_carriers": hidden,
        "o2_predictions": o2_predictions,
        "alt_b_sha256": alt_b.w_down_sha256(),
        "pca_sha256": pca.w_down_sha256(),
        "native_4096_present": False,
        "use_cache": False,
    }
    write_json(out_dir_path / "worker_result.json", result)
    decoder.assert_still_frozen()
    return result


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


def global_sanity(
    decoder: FrozenDecoder,
    value_proj: StaticSharedProjection,
    token_ids: list[int],
    *,
    scale: float,
) -> dict[str, Any]:
    unembed = decoder.unembedding_weight().detach().float()
    ids = torch.tensor(token_ids, dtype=torch.long)
    rows = unembed[ids.to(device=unembed.device)]
    norms = torch.linalg.vector_norm(rows, dim=-1, keepdim=True).clamp_min(1.0e-12)
    native = (scale * rows / norms).to(dtype=torch.float32)
    recon = value_proj.project_up(value_proj.project_down(native)).to(
        device=native.device, dtype=torch.float32
    )
    rel_l2 = torch.linalg.vector_norm(native - recon, dim=-1) / torch.linalg.vector_norm(
        native, dim=-1
    ).clamp_min(1.0e-12)
    cosine = F.cosine_similarity(native, recon, dim=-1)
    w_t = rows
    dir_nat = (w_t * native).sum(dim=-1)
    dir_rec = (w_t * recon).sum(dim=-1)
    dir_ratio = dir_rec / dir_nat.clamp(min=1.0e-6)
    logits_nat = native @ unembed.transpose(0, 1)
    logits_rec = recon @ unembed.transpose(0, 1)
    self_nat = logits_nat[torch.arange(len(token_ids)), ids.to(device=logits_nat.device)]
    self_rec = logits_rec[torch.arange(len(token_ids)), ids.to(device=logits_rec.device)]
    self_ratio = self_rec / self_nat.clamp(min=1.0e-6)
    top_nat = logits_nat.topk(2, dim=-1)
    competing = []
    for i, token in enumerate(token_ids):
        order = top_nat.indices[i].tolist()
        competitor = int(order[0]) if int(order[0]) != int(token) else int(order[1])
        distortion = float(abs(logits_rec[i, competitor] - logits_nat[i, competitor]).item())
        competing.append(distortion)

    def _dist(values: torch.Tensor) -> dict[str, float]:
        v = values.detach().float().cpu()
        return {
            "min": float(v.min().item()),
            "max": float(v.max().item()),
            "mean": float(v.mean().item()),
            "median": float(v.median().item()),
            "p10": float(torch.quantile(v, 0.10).item()),
            "p90": float(torch.quantile(v, 0.90).item()),
        }

    return {
        "descriptive_only": True,
        "threshold_tuned_from_this_audit": False,
        "n_tokens": len(token_ids),
        "scale": scale,
        "did_not_select_or_remove_f02_targets": True,
        "distributions": {
            "target_direction_contribution_preservation": _dist(dir_ratio),
            "relative_l2_error": _dist(rel_l2),
            "cosine": _dist(cosine),
            "self_logit_contribution_ratio": _dist(self_ratio),
            "top_competing_logit_distortion": _dist(torch.tensor(competing, dtype=torch.float32)),
        },
    }


def run_g01_d01f2_r01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_repair_provenance()
    assert_firewalls()
    d01f2_snap = snapshot_d01f2_artifacts()
    d01f2_d01_snap = snapshot_d01f2_d01_artifacts()
    out = out_dir()
    if out.name in {D01F2_DIR_NAME, D01F2_D01_DIR_NAME}:
        raise InvalidConfigError("refusing to write into a sealed historical directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if torch.cuda.is_available():
        _free_cuda()
        free_b, total_b = torch.cuda.mem_get_info()
        if free_b < 18 * 1024 * 1024 * 1024:
            raise InvalidConfigError(
                f"need at least 18 GiB free VRAM for one 8B copy, found {free_b} bytes"
            )

    generator = freeze_generator_registration()
    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": "prospectively qualify ALT-B value projection repair for 8B F02",
        "does_not_train_e": True,
        "does_not_train_fevg": True,
        "does_not_migrate": True,
        "does_not_install_schema_0_3": True,
        "does_not_activate_p_sep": True,
        "does_not_redesign_memorytrap": True,
        "does_not_activate_f": True,
        "does_not_activate_learned_f07": True,
        "does_not_open_61000": True,
        "does_not_evaluate_63000": True,
        "does_not_freeze_c01": True,
        "does_not_implement_f12": True,
        "does_not_retune_scale": True,
        "does_not_evaluate_alt_a": True,
        "does_not_train_projection": True,
        "does_not_use_oracle_labels_to_construct_projection": True,
        "sealed_encode_value_scale": SEALED_ENCODE_VALUE_SCALE,
        "scale_convention": SCALE_CONVENTION,
        "injection": {
            "interface": "gated_residual",
            "site": "after_final_rmsnorm_lm_head_input",
            "gate": "fixed_one",
            "gate_value": 1.0,
        },
        "key_path": {
            "kind": "pca_unembed_tied",
            "seed": 0,
            "sample_rows": 8192,
            "center": True,
            "address_mode": "cosine_top1_v1",
        },
        "value_path": {
            "id": "ALT-B",
            "kind": KIND_SVD_LAST_MLP,
            "source_tensor_name": SOURCE_TENSOR_NAME,
            "algorithm": SVD_ALGORITHM,
            "rank": 1024,
            "sorting_convention": SORTING_CONVENTION,
            "sign_convention": SIGN_CONVENTION,
        },
        "classification_order": list(ALLOWED_CLASSES),
        "classification_tree_frozen_before_results": True,
        "census_or_restore_failure_class": CLASS_G,
        "replicate_role": REPLICATE_ROLE,
        "replicate_is_required_corroboration": REPLICATE_REQUIRED_CORROBORATION,
        "fresh_holdout_generator": generator,
        "o1_min_logprob_lift": 0.25,
        "o1_require_argmax": True,
        "branch": identity,
        "d01f2_primary_result": D01F2_CLASS_C,
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "d01f2_report_commit": D01F2_REPORT_COMMIT,
        "d01f2_d01_evidence_commit": D01F2_D01_EVIDENCE_COMMIT,
        "d01f2_d01_report_commit": identity["d01f2_d01_report_commit"],
        "preserved_d01f2_artifacts": d01f2_snap,
        "preserved_d01f2_d01_artifacts": d01f2_d01_snap,
        "canonical_topology": {
            "E_slots": CANONICAL_N_SLOTS,
            "E_kv_dim": CANONICAL_E_DIM,
            "S_dim": CANONICAL_S_DIM,
            "F": 0,
            "R_state": 0,
            "hard_ceiling_bytes": HARD_CEILING_BYTES,
        },
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_8_12_reconciliation_already_recorded": True,
    }
    write_json(out / "registration.json", registration)

    frozen = load_frozen_reader_config(config_path())
    if frozen.chassis.backbone.kind != KIND_QWEN3_8B:
        raise InvalidConfigError("feasibility YAML must pin kind qwen3_8b")
    if float(frozen.oracle.value_scale) != SEALED_ENCODE_VALUE_SCALE:
        raise InvalidConfigError("sealed EncodeValue scale drifted")
    thresholds = frozen.thresholds
    decoder = build_qwen3_8b(frozen.chassis.backbone)
    decoder.assert_still_frozen()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    down = last_mlp_down_proj_weight(decoder)
    if tuple(down.shape) != (QWEN3_8B_HIDDEN, 12288):
        raise InvalidConfigError(f"unexpected last MLP down_proj shape {tuple(down.shape)}")
    alt_b, alt_meta = svd_last_mlp_tied_canonical(
        down, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM
    )
    pca = pca_tied_projection(decoder.unembedding_weight(), e_dim=CANONICAL_E_DIM, seed=0)
    pca.kind = KIND_PCA_UNEMBED
    alt_b_path = out / ALT_B_NPY
    pca_path = out / PCA_NPY
    alt_b_file = save_static_projection_npy(alt_b, alt_b_path)
    pca_file = save_static_projection_npy(pca, pca_path)
    alt_b_reload = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    pca_reload = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    if alt_b_reload.w_down_sha256() != alt_b.w_down_sha256():
        raise InvalidConfigError("in-process ALT-B reload is not byte-identical")
    if pca_reload.w_down_sha256() != pca.w_down_sha256():
        raise InvalidConfigError("in-process PCA reload is not byte-identical")
    reload_out = out / "projection_reload_worker"
    _spawn(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "g01-d01f2-r01-projection-reload-worker",
            "--alt-b",
            str(alt_b_path),
            "--pca",
            str(pca_path),
            "--expected-alt-b",
            alt_b.w_down_sha256(),
            "--expected-pca",
            pca.w_down_sha256(),
            "--out",
            str(reload_out),
        ]
    )
    reload_payload = json.loads((reload_out / "worker_result.json").read_text(encoding="utf-8"))
    if not reload_payload["alt_b_match"] or not reload_payload["pca_match"]:
        raise InvalidConfigError("fresh-process static projection reload mismatch")
    if int(reload_payload["pid"]) == os.getpid():
        raise InvalidConfigError("projection reload worker did not run in a fresh process")

    static_manifest = {
        "canonical_state": False,
        "trajectory_state": False,
        "canonical_pom_memory": False,
        "source_tensor_name": SOURCE_TENSOR_NAME,
        "source_tensor_sha256": tensor_sha256(down),
        "source_tensor_shape": list(down.shape),
        "svd_algorithm": SVD_ALGORITHM,
        "dtype_used_to_derive_the_basis": "float32",
        "rank": 1024,
        "sorting_convention": SORTING_CONVENTION,
        "sign_convention": SIGN_CONVENTION,
        "w_down_shape": alt_meta["w_down_shape"],
        "w_up_shape": alt_meta["w_up_shape"],
        "alt_b": {
            **alt_b.as_census(),
            "w_down_sha256": alt_b.w_down_sha256(),
            "npy_sha256": alt_b_file,
            "npy_path": str(alt_b_path),
            **alt_meta,
        },
        "pca_key": {
            **pca.as_census(),
            "w_down_sha256": pca.w_down_sha256(),
            "npy_sha256": pca_file,
            "npy_path": str(pca_path),
            "seed": 0,
            "sample_rows": 8192,
            "center": True,
        },
        "fresh_process_reload": reload_payload,
        "model_pin": pin_payload(),
    }
    write_json(out / "static_projection_manifest.json", static_manifest)

    tokenizer = _qwen3_8b_tokenizer()
    hist_cues, hist_answers, hist_pairs = historical_f02_dev_tokens()
    blocked = set(hist_cues) | set(hist_answers)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    gov_bindings = build_bindings(
        prefix="eh-g01-d01f2-r01-gov",
        seed_hex=r01_seed(GOVERNING_SEED_OFFSET),
        eligible=eligible,
    )
    rep_bindings = build_bindings(
        prefix="eh-g01-d01f2-r01-rep",
        seed_hex=r01_seed(REPLICATE_SEED_OFFSET),
        eligible=eligible,
    )
    gov_payload = {
        "partition": "engineering_holdout",
        "track": "resa-full",
        "work_package": WORK_PACKAGE,
        "kind": "oracle_nonce_bindings",
        "namespace": R01_HOLDOUT_NAMESPACE,
        "seed_offset": GOVERNING_SEED_OFFSET,
        "seed": r01_seed(GOVERNING_SEED_OFFSET),
        "n_bindings": N_BINDINGS,
        "note": "Governing engineering-holdout nonce bindings. Frozen before reader scores.",
        "items": [
            {
                "id": b.id,
                "slot": b.slot,
                "cue_token": b.cue_token,
                "answer_token": b.answer_token,
            }
            for b in gov_bindings
        ],
    }
    fixture_path = write_holdout_fixture(gov_payload)
    loaded = load_r01_holdout_bindings(path=fixture_path)
    if [(b.cue_token, b.answer_token) for b in loaded] != [
        (b.cue_token, b.answer_token) for b in gov_bindings
    ]:
        raise InvalidConfigError("holdout fixture round-trip drifted")
    sanity_rng = rng_from_seed_hex(r01_seed(SANITY_SEED_OFFSET))
    sanity_ids = sanity_rng.sample(list(eligible), N_SANITY_TOKENS)
    gov_overlap = overlap_with_historical(
        gov_bindings, hist_cues=hist_cues, hist_answers=hist_answers, hist_pairs=hist_pairs
    )
    rep_overlap = overlap_with_historical(
        rep_bindings, hist_cues=hist_cues, hist_answers=hist_answers, hist_pairs=hist_pairs
    )
    holdout_manifest: dict[str, Any] = {
        "governing": {
            "role": "governing_qualification",
            "seed_offset": GOVERNING_SEED_OFFSET,
            "seed": r01_seed(GOVERNING_SEED_OFFSET),
            "binding_ids": [b.id for b in gov_bindings],
            "items": gov_payload["items"],
            "historical_overlap": gov_overlap,
        },
        "replicate": {
            "role": REPLICATE_ROLE,
            "required_corroboration": REPLICATE_REQUIRED_CORROBORATION,
            "ran": False,
            "seed_offset": REPLICATE_SEED_OFFSET,
            "seed": r01_seed(REPLICATE_SEED_OFFSET),
            "binding_ids": [b.id for b in rep_bindings],
            "items": [
                {
                    "id": b.id,
                    "slot": b.slot,
                    "cue_token": b.cue_token,
                    "answer_token": b.answer_token,
                }
                for b in rep_bindings
            ],
            "historical_overlap": rep_overlap,
        },
        "n_eligible_tokens": len(eligible),
        "fixture_path": str(fixture_path),
        "did_not_use_dev_oracle_bindings_json": True,
        "did_not_search_alt_b_reconstruction_quality": True,
    }
    if not bool(gov_overlap["disjoint_from_d01_d01f2_development_oracle"]):
        raise InvalidConfigError("governing holdout overlaps D01/D01F2 development oracle")
    if not bool(rep_overlap["disjoint_from_d01_d01f2_development_oracle"]):
        raise InvalidConfigError("replicate holdout overlaps D01/D01F2 development oracle")
    write_json(out / "fresh_holdout_manifest.json", holdout_manifest)

    sanity = global_sanity(decoder, alt_b, sanity_ids, scale=SEALED_ENCODE_VALUE_SCALE)
    sanity["seed_offset"] = SANITY_SEED_OFFSET
    sanity["seed"] = r01_seed(SANITY_SEED_OFFSET)
    write_json(out / "projection_global_sanity.json", sanity)

    spec = _reader_spec(frozen.chassis)
    n_slots = CANONICAL_N_SLOTS
    native_rows = []
    for binding in gov_bindings:
        bank = native_single_slot_bank(
            decoder, binding, n_slots=n_slots, value_scale=SEALED_ENCODE_VALUE_SCALE
        )
        mem = _diag_chassis(
            frozen.chassis,
            decoder,
            oracle_state_from_e(bank, work_package=WORK_PACKAGE),
            key_dim=decoder.hidden_dim(),
            value_dim=decoder.hidden_dim(),
            n_slots=n_slots,
            memory_interface=GatedResidualInterface(spec),
        )
        none = _diag_chassis(
            frozen.chassis,
            decoder,
            oracle_state_from_e(bank, work_package=WORK_PACKAGE),
            key_dim=decoder.hidden_dim(),
            value_dim=decoder.hidden_dim(),
            n_slots=n_slots,
            memory_interface=GatedResidualInterface(spec),
        )
        row = _o1_pair(mem, none, binding, thresholds)
        row["pathway"] = "native_4096_gated_residual_single_slot"
        row["canonical_state"] = False
        native_rows.append(row)
    native_pass = all(int(r["passed"]) == 1 for r in native_rows)
    _write_csv(out / "native_o1.csv", native_rows)

    stop: str | None = None
    alt_b_o1_pass: bool | None = None
    bypass_pass: bool | None = None
    address_pass: bool | None = None
    intact_argmax_pass: bool | None = None
    selective: bool | None = None
    restore_ok: bool | None = None
    hidden_carrier = False
    projected_rows: list[dict[str, Any]] = skipped_rows("not_run")
    bypass_rows: list[dict[str, Any]] = skipped_rows("not_run")
    address_rows: list[dict[str, Any]] = skipped_rows("not_run")
    control_rows: list[dict[str, Any]] = skipped_rows("not_run")
    swap_rows: list[dict[str, Any]] = skipped_rows("not_run")
    restore_payload: dict[str, Any] = {"ran": False, "reason": "not_run"}
    intact_e = None
    if not native_pass:
        stop = CLASS_B
        projected_rows = skipped_rows(CLASS_B)
        bypass_rows = skipped_rows(CLASS_B)
        address_rows = skipped_rows(CLASS_B)
        control_rows = skipped_rows(CLASS_B)
        swap_rows = skipped_rows(CLASS_B)
        restore_payload = {"ran": False, "reason": CLASS_B}
    else:
        intact_e = build_dual_projected_oracle_episodic(
            decoder,
            gov_bindings,
            pca,
            alt_b,
            n_slots=n_slots,
            value_scale=SEALED_ENCODE_VALUE_SCALE,
            key_dim=CANONICAL_E_DIM,
            value_dim=CANONICAL_E_DIM,
        )
        if intact_e.values.shape[-1] != CANONICAL_E_DIM:
            raise InvalidConfigError("native 4096-d values survived into compact E")
        projected_rows = []
        for binding in gov_bindings:
            isolated = isolate_occupied_slot(intact_e, binding.slot)
            mem = _diag_chassis(
                frozen.chassis,
                decoder,
                oracle_state_from_e(isolated, work_package=WORK_PACKAGE),
                key_dim=CANONICAL_E_DIM,
                value_dim=CANONICAL_E_DIM,
                n_slots=n_slots,
                memory_interface=dual_interface(spec, pca, alt_b),
            )
            none = _diag_chassis(
                frozen.chassis,
                decoder,
                oracle_state_from_e(isolated, work_package=WORK_PACKAGE),
                key_dim=CANONICAL_E_DIM,
                value_dim=CANONICAL_E_DIM,
                n_slots=n_slots,
                memory_interface=dual_interface(spec, pca, alt_b),
            )
            row = _o1_pair(mem, none, binding, thresholds)
            row["pathway"] = "alt_b_1024_gated_residual_single_slot"
            row["native_4096_persistent"] = False
            projected_rows.append(row)
        alt_b_o1_pass = all(int(r["passed"]) == 1 for r in projected_rows)
        if not alt_b_o1_pass:
            stop = CLASS_C
            bypass_rows = skipped_rows(CLASS_C)
            address_rows = skipped_rows(CLASS_C)
            control_rows = skipped_rows(CLASS_C)
            swap_rows = skipped_rows(CLASS_C)
            restore_payload = {"ran": False, "reason": CLASS_C}

    _write_csv(out / "projected_o1.csv", projected_rows)

    if stop is None and intact_e is not None:
        cue_to_slot = {b.cue_token: b.slot for b in gov_bindings}
        bypass_iface = CorrectSlotBypassProjectedInterface(spec, alt_b, cue_to_slot)
        bypass_rows = []
        for binding in gov_bindings:
            mem = _diag_chassis(
                frozen.chassis,
                decoder,
                oracle_state_from_e(intact_e, work_package=WORK_PACKAGE),
                key_dim=CANONICAL_E_DIM,
                value_dim=CANONICAL_E_DIM,
                n_slots=n_slots,
                memory_interface=bypass_iface,
            )
            none = _diag_chassis(
                frozen.chassis,
                decoder,
                oracle_state_from_e(intact_e, work_package=WORK_PACKAGE),
                key_dim=CANONICAL_E_DIM,
                value_dim=CANONICAL_E_DIM,
                n_slots=n_slots,
                memory_interface=CorrectSlotBypassProjectedInterface(spec, alt_b, cue_to_slot),
            )
            row = _o1_pair(mem, none, binding, thresholds)
            row["pathway"] = "correct_slot_bypass_alt_b"
            bypass_rows.append(row)
        bypass_pass = all(int(r["passed"]) == 1 for r in bypass_rows)
        if not bypass_pass:
            stop = CLASS_D
            address_rows = skipped_rows(CLASS_D)
            control_rows = skipped_rows(CLASS_D)
            swap_rows = skipped_rows(CLASS_D)
            restore_payload = {"ran": False, "reason": CLASS_D}
    _write_csv(out / "correct_slot_bypass.csv", bypass_rows)

    report: dict[str, Any] | None = None
    if stop is None and intact_e is not None:
        address_rows = []
        n_rank = 0
        for binding in gov_bindings:
            hidden = decoder.forward(binding.cue_ids()).hidden
            query = pca.project_down(hidden[0, -1]).unsqueeze(0)
            keys = intact_e.keys[:N_BINDINGS]
            scores = cosine_matrix(query, keys, eps=1.0e-12)[0]
            order = sorted(range(N_BINDINGS), key=lambda j: (-float(scores[j].item()), j))
            rank = int(order.index(binding.slot) + 1)
            n_rank += int(rank == 1)
            others = [float(scores[j].item()) for j in range(N_BINDINGS) if j != binding.slot]
            nearest = max(others) if others else float("-inf")
            margin = float(scores[binding.slot].item()) - float(nearest)
            addr_row: dict[str, Any] = {
                "cue_id": binding.id,
                "cue_slot": binding.slot,
                "correct_slot_rank": rank,
                "nearest_other_margin": margin,
                "query_norm": float(torch.linalg.vector_norm(query).item()),
                "key_norm_correct": float(torch.linalg.vector_norm(keys[binding.slot]).item()),
            }
            for j in range(N_BINDINGS):
                addr_row[f"slot_{j}_score"] = float(scores[j].item())
            address_rows.append(addr_row)
        address_pass = n_rank == N_BINDINGS
        intact_ch = _diag_chassis(
            frozen.chassis,
            decoder,
            oracle_state_from_e(intact_e, work_package=WORK_PACKAGE),
            key_dim=CANONICAL_E_DIM,
            value_dim=CANONICAL_E_DIM,
            n_slots=n_slots,
            memory_interface=dual_interface(spec, pca, alt_b),
        )
        intact_results = evaluate_condition(intact_ch, gov_bindings)
        intact_argmax_pass = all(r.correct for r in intact_results)
        hidden_carrier = hidden_carrier or bool(intact_ch.hidden_carrier_scan())
        if not address_pass:
            stop = CLASS_E
            control_rows = skipped_rows(CLASS_E)
            swap_rows = skipped_rows(CLASS_E)
            restore_payload = {"ran": False, "reason": CLASS_E}
        else:
            donor_bindings = [
                OracleBinding(
                    id=f"{b.id}-donor",
                    slot=b.slot,
                    cue_token=b.cue_token,
                    answer_token=gov_bindings[(i + 1) % len(gov_bindings)].answer_token,
                )
                for i, b in enumerate(gov_bindings)
            ]
            donor = build_dual_projected_oracle_episodic(
                decoder,
                donor_bindings,
                pca,
                alt_b,
                n_slots=n_slots,
                value_scale=SEALED_ENCODE_VALUE_SCALE,
                key_dim=CANONICAL_E_DIM,
                value_dim=CANONICAL_E_DIM,
            )
            permuted = permute_values(intact_e)
            erased = erase_bank(intact_e)
            rnd = random_same_shape(intact_e, seed=GOVERNING_SEED_OFFSET + 17)
            empty = empty_episodic(
                n_slots=n_slots, key_dim=CANONICAL_E_DIM, value_dim=CANONICAL_E_DIM
            )
            cond_map = {
                "o2_intact": intact_results,
                "o2_permuted": evaluate_condition(
                    _diag_chassis(
                        frozen.chassis,
                        decoder,
                        oracle_state_from_e(permuted, work_package=WORK_PACKAGE),
                        key_dim=CANONICAL_E_DIM,
                        value_dim=CANONICAL_E_DIM,
                        n_slots=n_slots,
                        memory_interface=dual_interface(spec, pca, alt_b),
                    ),
                    gov_bindings,
                ),
                "o2_erased": evaluate_condition(
                    _diag_chassis(
                        frozen.chassis,
                        decoder,
                        oracle_state_from_e(erased, work_package=WORK_PACKAGE),
                        key_dim=CANONICAL_E_DIM,
                        value_dim=CANONICAL_E_DIM,
                        n_slots=n_slots,
                        memory_interface=dual_interface(spec, pca, alt_b),
                    ),
                    gov_bindings,
                ),
                "o2_random": evaluate_condition(
                    _diag_chassis(
                        frozen.chassis,
                        decoder,
                        oracle_state_from_e(rnd, work_package=WORK_PACKAGE),
                        key_dim=CANONICAL_E_DIM,
                        value_dim=CANONICAL_E_DIM,
                        n_slots=n_slots,
                        memory_interface=dual_interface(spec, pca, alt_b),
                    ),
                    gov_bindings,
                ),
                "o2_wrong_donor": evaluate_condition(
                    _diag_chassis(
                        frozen.chassis,
                        decoder,
                        oracle_state_from_e(donor, work_package=WORK_PACKAGE),
                        key_dim=CANONICAL_E_DIM,
                        value_dim=CANONICAL_E_DIM,
                        n_slots=n_slots,
                        memory_interface=dual_interface(spec, pca, alt_b),
                    ),
                    gov_bindings,
                ),
                "o2_no_memory": evaluate_condition(
                    _diag_chassis(
                        frozen.chassis,
                        decoder,
                        oracle_state_from_e(empty, work_package=WORK_PACKAGE),
                        key_dim=CANONICAL_E_DIM,
                        value_dim=CANONICAL_E_DIM,
                        n_slots=n_slots,
                        memory_interface=dual_interface(spec, pca, alt_b),
                    ),
                    gov_bindings,
                ),
            }
            control_rows = []
            for condition, results in cond_map.items():
                for binding, result in zip(gov_bindings, results, strict=True):
                    control_rows.append(
                        {
                            "condition": condition,
                            "cue_id": binding.id,
                            "cue_slot": binding.slot,
                            "answer_id": binding.answer_token,
                            "predicted_id": result.predicted_id,
                            "correct": int(result.correct),
                            "logprob_target": result.logprob_target,
                            "margin": result.margin,
                        }
                    )
            o1_summary = {
                "passed": bool(alt_b_o1_pass),
                "with_memory_correct": True,
            }
            intact_state = oracle_state_from_e(intact_e, work_package=WORK_PACKAGE)
            donor_state = oracle_state_from_e(donor, work_package=WORK_PACKAGE)
            intact_probes = {b.slot: probe_binding(intact_ch, b) for b in gov_bindings}
            swap_ok = True
            swap_rows = []
            for target in gov_bindings:
                iid = make_intervention_id("slot-substitute", {"slot": str(target.slot)})
                swapped = substitute_slot(
                    intact_state, donor_state, target.slot, intervention_id=iid
                )
                chassis = _diag_chassis(
                    frozen.chassis,
                    decoder,
                    swapped,
                    key_dim=CANONICAL_E_DIM,
                    value_dim=CANONICAL_E_DIM,
                    n_slots=n_slots,
                    memory_interface=dual_interface(spec, pca, alt_b),
                )
                hidden_carrier = hidden_carrier or bool(chassis.hidden_carrier_scan())
                for probe in gov_bindings:
                    result = probe_binding(chassis, probe)
                    expected = (
                        donor_answer_for(gov_bindings, target.slot)
                        if probe.slot == target.slot
                        else probe.answer_token
                    )
                    intact_lp = intact_probes[probe.slot].logprob_target
                    delta = result.logprob_target - intact_lp
                    is_target = probe.slot == target.slot
                    if is_target:
                        ok = result.predicted_id == expected
                        if result.predicted_id == probe.answer_token:
                            ok = False
                    else:
                        ok = result.predicted_id == probe.answer_token
                        if abs(delta) > thresholds.slot_swap_unrelated_max_logprob_abs_delta:
                            ok = False
                    swap_ok = swap_ok and ok
                    swap_rows.append(
                        {
                            "kind": "donor",
                            "target_slot": target.slot,
                            "probe_slot": probe.slot,
                            "predicted_id": result.predicted_id,
                            "expected_id": expected,
                            "ok": int(ok),
                            "logprob_delta_from_intact": delta,
                            "collateral": int(not is_target),
                        }
                    )
                sham_id = make_intervention_id("sham", {"slot": str(target.slot)})
                sham_state = sham_restore(
                    intact_state, sham_pair_id=f"slot-swap:{target.slot}", intervention_id=sham_id
                )
                sham_ch = _diag_chassis(
                    frozen.chassis,
                    decoder,
                    sham_state,
                    key_dim=CANONICAL_E_DIM,
                    value_dim=CANONICAL_E_DIM,
                    n_slots=n_slots,
                    memory_interface=dual_interface(spec, pca, alt_b),
                )
                sham_result = probe_binding(sham_ch, target)
                sham_ok = sham_result.predicted_id == target.answer_token
                swap_ok = swap_ok and sham_ok
                swap_rows.append(
                    {
                        "kind": "sham",
                        "target_slot": target.slot,
                        "probe_slot": target.slot,
                        "predicted_id": sham_result.predicted_id,
                        "expected_id": target.answer_token,
                        "ok": int(sham_ok),
                    }
                )
            true_single_ok = bool(alt_b_o1_pass)
            classification = classify_interface(
                o1=o1_summary,
                intact_results=intact_results,
                permuted_results=cond_map["o2_permuted"],
                erased_results=cond_map["o2_erased"],
                random_results=cond_map["o2_random"],
                wrong_donor_results=cond_map["o2_wrong_donor"],
                swap_ok=swap_ok and true_single_ok,
                thresholds=thresholds,
            )
            selective = classification == SELECTIVE_PASS and bool(intact_argmax_pass)
            report = {
                "classification": classification,
                "intact_predictions": [r.predicted_id for r in intact_results],
                "intact_accuracy": _accuracy(intact_results),
                "permuted_accuracy": _accuracy(cond_map["o2_permuted"]),
                "erased_accuracy": _accuracy(cond_map["o2_erased"]),
                "random_accuracy": _accuracy(cond_map["o2_random"]),
                "wrong_donor_accuracy": _accuracy(cond_map["o2_wrong_donor"]),
                "no_memory_accuracy": _accuracy(cond_map["o2_no_memory"]),
                "swap_ok": swap_ok,
            }
            cue0 = gov_bindings[0].cue_ids()
            parent_logits = intact_ch.probe(cue0).detach().cpu()
            snap = out / "restore" / "snapshot"
            write_restore_snapshot(
                snap, state=intact_ch.state, input_ids=cue0, logits=parent_logits
            )
            cues = torch.cat([b.cue_ids() for b in gov_bindings], dim=0)
            torch.save(cues.detach().cpu(), snap / "o2_cues.pt")
            live_hash = hash_state(intact_ch.state)
            parent_pid = os.getpid()
            decoder.module.to("cpu")
            del intact_ch
            del decoder
            del mem
            del none
            del chassis
            del sham_ch
            _free_cuda()
            worker_out = out / "restore" / "worker"
            _spawn(
                [
                    sys.executable,
                    "-m",
                    "pom_resa_full",
                    "g01-d01f2-r01-restore-worker",
                    "--snapshot",
                    str(snap),
                    "--alt-b",
                    str(alt_b_path),
                    "--pca",
                    str(pca_path),
                    "--out",
                    str(worker_out),
                ]
            )
            worker = json.loads((worker_out / "worker_result.json").read_text(encoding="utf-8"))
            restored_logits = torch.load(
                worker_out / "logits.pt", map_location="cpu", weights_only=True
            )
            logit_cmp = compare_logits(
                parent_logits,
                restored_logits,
                atol=thresholds.restore_logits_max_abs,
                rtol=frozen.chassis.restore_tolerance.logits_rtol,
            )
            preds_match = worker.get("o2_predictions") == report["intact_predictions"]
            hash_ok = worker["restored_state_hash"] == live_hash
            logits_ok = float(logit_cmp["max_abs"]) <= thresholds.restore_logits_max_abs
            no_carriers = list(worker["hidden_carriers"]) == []
            restore_ok = bool(
                hash_ok
                and logits_ok
                and preds_match
                and no_carriers
                and int(worker["pid"]) != parent_pid
            )
            hidden_carrier = hidden_carrier or (not no_carriers)
            restore_payload = {
                "ran": True,
                "ok": restore_ok,
                "parent_pid": parent_pid,
                "worker_pid": worker["pid"],
                "fresh_process": int(worker["pid"]) != parent_pid,
                "state_hash": live_hash,
                "restored_state_hash": worker["restored_state_hash"],
                "logits_max_abs": logit_cmp["max_abs"],
                "parent_o2_predictions": report["intact_predictions"],
                "worker_o2_predictions": worker.get("o2_predictions"),
                "hidden_carriers_worker": worker["hidden_carriers"],
                "alt_b_sha256_worker": worker["alt_b_sha256"],
                "native_4096_present": worker["native_4096_present"],
            }

    _write_csv(out / "address_score_matrix.csv", address_rows)
    _write_csv(out / "full_reader_controls.csv", control_rows)
    _write_csv(out / "slot_interventions.csv", swap_rows)
    write_json(out / "restore_replay.json", restore_payload)

    compact = prospective_tensor_bytes(
        n_slots=CANONICAL_N_SLOTS,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
        s_dim=CANONICAL_S_DIM,
        kv_dtype=torch.bfloat16,
        context_dim=0,
    )
    live = empty_state(work_package=WORK_PACKAGE)
    live.E = empty_episodic(
        n_slots=CANONICAL_N_SLOTS, key_dim=CANONICAL_E_DIM, value_dim=CANONICAL_E_DIM
    )
    live.S = empty_context(hidden_dim=CANONICAL_S_DIM)
    live_census = census_state(live).as_dict()
    compact_ok = int(compact["total_logical_bytes"]) <= HARD_CEILING_BYTES
    state_census = {
        "canonical_topology": {
            "E_slots": CANONICAL_N_SLOTS,
            "E.keys": [CANONICAL_N_SLOTS, CANONICAL_E_DIM],
            "E.values": [CANONICAL_N_SLOTS, CANONICAL_E_DIM],
            "S": CANONICAL_S_DIM,
            "F": 0,
            "R_state": 0,
        },
        "alt_b_is_static_parameter": True,
        "pca_key_is_static_parameter": True,
        "schema_0_3_installed": False,
        "live_float32_census": live_census,
        "projected_compact_bf16": compact,
        "projected_compact_total": compact["total_logical_bytes"],
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "compact_under_ceiling": compact_ok,
        "recomputed_from_actual_tensors": True,
    }
    write_json(out / "state_census.json", state_census)
    hidden_audit = {
        "hidden_carrier_found": hidden_carrier,
        "hidden_carrier_scan": "FAIL" if hidden_carrier else "PASS_declared_only",
        "static_projection_not_trajectory_state": True,
    }
    write_json(out / "hidden_carrier_audit.json", hidden_audit)

    primary = classify_repair(
        hidden_carrier=hidden_carrier,
        restore_ok=restore_ok if stop is None else True,
        compact_ok=compact_ok,
        native_o1=native_pass,
        alt_b_o1=alt_b_o1_pass,
        bypass=bypass_pass,
        address_rank=address_pass,
        intact_argmax=intact_argmax_pass,
        selective=selective,
    )
    if stop is not None and not hidden_carrier:
        primary = stop
    scientific = {
        "allowed_classes": list(ALLOWED_CLASSES),
        "primary": primary,
        "work_package": WORK_PACKAGE,
        "native_o1_8_of_8": native_pass,
        "alt_b_o1_8_of_8": alt_b_o1_pass,
        "correct_slot_bypass_8_of_8": bypass_pass,
        "cosine_top1_address_8_of_8": address_pass,
        "intact_o2_argmax_8_of_8": intact_argmax_pass,
        "selective_pass": primary == CLASS_A,
        "f02_selective_pass": primary == CLASS_A,
        "authorizes_e_training": False,
        "trained_e": False,
        "trained_fevg": False,
        "migrated": False,
        "schema_0_3_installed": False,
        "p_sep": False,
        "enable_F": False,
        "opened_61000": False,
        "evaluated_63000": False,
        "f12_implemented": False,
        "d01f2_primary_result": D01F2_CLASS_C,
        "d01f2_d01_primary": "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE",
        "stop_reason": stop,
        "reader_report": report,
        "hidden_carrier": hidden_carrier,
        "restore_ok": restore_ok,
        "compact_ok": compact_ok,
    }
    write_json(out / "scientific_classification.json", scientific)
    write_json(out / "next_stage_readiness.json", next_stage_for(primary))

    hours = (time.perf_counter() - t0) / 3600.0
    peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    resource = {
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "charged_usd_not_estimated": True,
        "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_8_12_reconciliation_already_recorded": True,
        "new_accounting_reconciliation": False,
        "peak_vram_bytes": peak_vram,
        "gpu_name": gpu_name,
        "hard_stop_usd": HARD_STOP_USD,
        "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
    }
    write_json(out / "resource_snapshot.json", resource)
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "selective_pass": primary == CLASS_A,
        "trained_e": False,
        "trained_fevg": False,
        "migrated": False,
        "schema_0_3_installed": False,
        "opened_61000": False,
        "evaluated_63000": False,
        "f12_implemented": False,
        "p_sep": False,
        "enable_F": False,
        "accelerator_hours": hours,
        "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "d01f2_d01_evidence_commit": D01F2_D01_EVIDENCE_COMMIT,
        "d01f2_d01_report_commit": identity["d01f2_d01_report_commit"],
        "native_o1_8_of_8": native_pass,
        "alt_b_o1_8_of_8": alt_b_o1_pass,
        "stop_reason": stop,
    }
    write_json(out / "summary.json", summary)
    extra = [ALT_B_NPY, PCA_NPY]
    records = [
        file_record(out / name, git_tracked=True)
        for name in list(REQUIRED_ARTIFACTS[:-1]) + extra
        if (out / name).is_file()
    ]
    write_manifest(
        out / "manifest.json",
        records,
        work_package=WORK_PACKAGE,
        status=primary,
        trained_fevg=False,
        selective_pass_claimed=primary == CLASS_A,
    )
    verify_sealed(d01f2_snap, D01F2_REQUIRED_ARTIFACTS, g01_d01f2_dir())
    verify_sealed(
        d01f2_d01_snap,
        D01F2_D01_REQUIRED_ARTIFACTS,
        artifacts_dir() / D01F2_D01_DIR_NAME,
    )
    if persist_ledger:
        quote = load_provider_quote()
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description="G01-D01F2-R01 local Qwen3-8B ALT-B reader repair; USD not estimated",
                accelerator_hours=hours,
                peak_vram_bytes=peak_vram,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "primary": primary}


def main() -> int:
    payload = run_g01_d01f2_r01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
