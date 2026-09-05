"""Executable body of G01-D01F4-RI04-D04-R02."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_INPUT_DIMS,
    MEMORY_PREFIX_TEXT,
    QUERY_PREFIX_TEXT,
    READER_NAME,
    SCAFFOLD_ID,
    NonlinearSharedCompiler,
    embedding_table_norm_stats,
    freeze_norm_ceiling,
    freeze_scaffold,
)
from pom_resa_full.backbone.projected_reader import DualProjectedMatchedKVWriter
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_CI,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    CAL_RANDOM_REPLICATE_SEED_OFFSET,
    CAL_SHAM_REPLICATE_SEED_OFFSET,
    CALIBRATION_IDS,
    CATASTROPHIC_DROP_FRAC,
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    D04_EXPOSED_IDS,
    DEV_COMPILER_N_ANSWERS,
    DIAGNOSTIC_STRATA,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FINAL_IDS,
    FROZEN_TAU,
    LOADS,
    MULTI_SLOT_IDS,
    MULTI_SLOT_ROUTING_MIN,
    N_BANKS_LOAD4,
    N_BANKS_LOAD8,
    N_BANKS_LOAD16,
    N_CALIBRATION,
    N_FINAL,
    N_RANDOM_CALIBRATION,
    N_SHAM_CALIBRATION,
    OPEN_SET_NULL_MIN,
    POM_INHERITED_STATE_CEILING_BYTES,
    R01_CANARY_IDS,
    R01_FINAL_IDS,
    RANDOM_E_SEED_OFFSET,
    REVISION_PREFIX,
    SEMANTIC_CRN_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    UNMATCHED_IDS,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    donor_direction_pairs,
    freeze_generator_registration,
)
from pom_resa_full.g01_d01f1 import pin_memtrapbench
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _spawn,
    native_4096_present,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f2_r01 import DIR_NAME as F2R01_DIR_NAME
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash, s_hash
from pom_resa_full.g01_d01f3_m01 import build_m01_chassis, config_path
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import aligned_fidelity, encode_text
from pom_resa_full.g01_d01f4_g00_d01_r01 import render_chat_prompt
from pom_resa_full.g01_d01f4_ri02 import remap_occupied
from pom_resa_full.g01_d01f4_ri04_d01_run import _fill_episodic
from pom_resa_full.g01_d01f4_ri04_d04 import (
    D03_COMPILER_V_2048_NAME,
    D03_COMPILER_V_8192_NAME,
    D03_COMPILER_V_FROZEN_NAME,
)
from pom_resa_full.g01_d01f4_ri04_d04_r01 import D04_REQUIRED_ARTIFACTS, removal_fraction
from pom_resa_full.g01_d01f4_ri04_d04_r01_run import (
    _direct_eopt_value,
    _erase_slot,
    _eval_read,
    _identity_record,
    _logit_delta,
    _mark_current,
    _single_slot_state,
    _swap_dim,
    _tokenize_hist,
    load_named_histories,
)
from pom_resa_full.g01_d01f4_ri04_d04_r02 import (
    ALLOWED_CLASSES,
    CLASS_A,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    R01_EVIDENCE_COMMIT,
    R01_FROZEN_HASH_KEYS,
    R01_PRIMARY_PRESERVED,
    R01_REPORT_COMMIT,
    R01_REQUIRED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_compiler_sha256,
    assert_firewalls,
    assert_frozen_tau,
    assert_r02_provenance,
    audit_r01_donor_sham,
    bootstrap_mean_ci,
    causal_erasure_ok,
    causal_specificity_label,
    classify_primary,
    d04_dir,
    directeopt_source_sha256,
    donor_direction_gate,
    donor_direction_pair_ok,
    donor_specific,
    effect_bearing,
    effect_coverage_gate,
    freeze_directeopt_audit_contract,
    freeze_prospective_gates,
    identities_hash,
    interpretation_corrections,
    next_stage_for,
    no_memory_equivalent,
    out_dir,
    r01_dir,
    register_epsilon_semantic,
    reject_undeclared_restore_fields,
    ri04_d03_dir,
    sham_does_not_reproduce,
    skip_row,
    specificity_on_effect_bearing,
    stratum_generality_gate,
    summarize_deltas,
    utility_gate,
    writer_readiness_design_only,
)
from pom_resa_full.g01_d01f4_ri04_run import serving_generate
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_N_SLOTS,
    G01_8B_SCHEMA_VERSION,
    empty_adopted_8b_state,
    replace_component,
    validate_g01_8b_schema,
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
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)


def _hash_seed(*parts: str) -> int:
    material = "|".join([WORK_PACKAGE, *parts]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def _crn_seed(fid: str) -> int:
    return _hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), fid, "R0")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    from pom_resa_full.g01_d01f2_e01 import _write_csv as _impl

    _impl(path, rows)


def _randn_e(*, offset: int, fixture_id: str, replicate: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(_hash_seed(str(offset), fixture_id, str(replicate)))
    return torch.randn(CANONICAL_E_DIM, generator=gen)


def _matched_sham(legal: torch.Tensor, *, fixture_id: str, replicate: int) -> torch.Tensor:
    raw = _randn_e(
        offset=CAL_SHAM_REPLICATE_SEED_OFFSET, fixture_id=fixture_id, replicate=replicate
    )
    legal_norm = float(legal.detach().float().norm().item())
    raw_norm = float(raw.float().norm().item())
    if raw_norm <= 1.0e-12 or legal_norm <= 1.0e-12:
        return raw
    return raw * (legal_norm / raw_norm)


def _write_placeholders(o: Path, reason: str) -> None:
    placeholder = skip_row(reason)
    csv_names = (
        "semantic_calibration.csv",
        "donor_direction_results.csv",
        "semantic_single_slot.csv",
        "semantic_multi_slot.csv",
        "semantic_slot_surgery.csv",
    )
    json_names = (
        "semantic_calibration_manifest.json",
        "negligible_effect_registration.json",
        "sham_nuisance_distribution.json",
        "random_nuisance_distribution.json",
        "donor_direction_fixture_manifest.json",
        "donor_direction_gates.json",
        "r02_final_partition_hashes.json",
        "semantic_single_slot_summary.json",
        "semantic_effect_coverage.json",
        "semantic_stratum_analysis.json",
        "semantic_erasure_equivalence.json",
        "semantic_fnm_equivalence.json",
        "semantic_sham_specificity.json",
        "semantic_donor_specificity.json",
        "semantic_single_slot_gates.json",
        "semantic_multi_slot_gates.json",
        "semantic_revision_diagnostic.json",
        "restore_preboundary.json",
        "restore_replay.json",
        "state_census.json",
        "ephemeral_state_audit.json",
        "hidden_carrier_audit.json",
    )
    for name in csv_names:
        if not (o / name).is_file():
            _write_csv(o / name, [placeholder])
    for name in json_names:
        if not (o / name).is_file():
            write_json(o / name, placeholder)


def run_restore_worker(
    *,
    snapshot: Path,
    compiler_path: Path,
    arm: str,
    ceiling: float,
    tau: float,
    out_dir_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    replay_path = snapshot / "replay.json"
    payload_in = json.loads(replay_path.read_text(encoding="utf-8"))
    reject_undeclared_restore_fields(payload_in)
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    tokenizer = _qwen3_8b_tokenizer()
    scaffold = freeze_scaffold(tokenizer)
    pca_path = artifacts_dir() / F2R01_DIR_NAME / PCA_NPY
    alt_b_path = artifacts_dir() / F2R01_DIR_NAME / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    writer = DualProjectedMatchedKVWriter(
        value_scale=SEALED_VALUE_SCALE, key_projection=pca, value_projection=alt_b
    )
    compiler_sha = sha256_file(compiler_path)
    assert_compiler_sha256(compiler_sha)
    compiler = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS[str(arm)], bias=False)
    mapped = torch.load(compiler_path, map_location=decoder.device, weights_only=True)
    compiler.load_state_dict(mapped)
    compiler.to(device=decoder.device)
    compiler.eval()
    for p in compiler.parameters():
        p.requires_grad_(False)
    state = load_state(snapshot)
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    chassis.state = state
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    episodic = chassis.state.E
    if episodic is None:
        raise InvalidConfigError("restored state has no E")
    device = torch.device(decoder.device)
    probes_out: list[dict[str, Any]] = []
    for probe in list(payload_in.get("probes") or []):
        reject_undeclared_restore_fields(probe)
        cue_ids = [int(x) for x in probe["cue_ids"]]
        prompt_ids = [int(x) for x in probe["query_ids"]]
        target_ids = [int(x) for x in probe["target_ids"]]
        cue_t = torch.tensor([cue_ids], dtype=torch.long, device=device)
        query_key = writer.encode_key(decoder, cue_t).float()
        kind = str(probe.get("kind", "intact"))
        e_use = episodic
        force_nm = kind == "force_no_memory"
        if kind == "erase":
            e_use = _erase_slot(episodic, int(probe["erase_slot"]))
        scored = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=e_use,
            query_key=query_key,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            tau=float(tau),
            ceiling=float(ceiling),
            device=device,
            force_no_memory=force_nm,
        )
        probes_out.append(
            {
                "kind": kind,
                "selected_slot": scored["selected_slot"],
                "null": bool(scored["null"]),
                "mean_logprob": float(scored["mean_logprob"]),
                "intended_slot": probe.get("intended_slot"),
            }
        )
    hidden = chassis.hidden_carrier_scan()
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "arm": str(arm),
        "tau": float(tau),
        "compiler_sha256": compiler_sha,
        "state_hash": hash_state(chassis.state),
        "e_hash": e_hash(chassis.state),
        "s_hash": s_hash(chassis.state),
        "hidden_carriers": hidden,
        "native_4096_present": native_4096_present(chassis.state),
        "compact_bytes": compact_es_bytes(chassis.state),
        "serialized_continuous_token": False,
        "token_regenerated_from_e_value": True,
        "routing_recomputed_from_query": True,
        "probes": probes_out,
    }
    write_json(out_dir_path / "worker.json", payload)
    return payload


def _prepare_hist(tokenizer: Any, hist: dict[str, Any]) -> dict[str, Any]:
    prompt_ids, target_ids = _tokenize_hist(tokenizer, hist)
    hist["prompt_ids"] = prompt_ids
    hist["target_ids"] = target_ids
    return hist


def _within_stratum_donors(hists: list[dict[str, Any]]) -> dict[str, str]:
    donor_of: dict[str, str] = {}
    for stratum in DIAGNOSTIC_STRATA:
        group = [h for h in hists if h["stratum"] == stratum]
        group = sorted(
            group,
            key=lambda h: identities_hash([_identity_record(h, h["prompt_ids"], h["target_ids"])]),
        )
        n = len(group)
        for i, hist in enumerate(group):
            donor_of[str(hist["fixture_id"])] = str(group[(i + 1) % n]["fixture_id"])
    return donor_of


def run_g01_d01f4_ri04_d04_r02(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_r02_provenance()
    assert_firewalls()
    r01_snap = snapshot_dir_artifacts(
        r01_dir(),
        R01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=R01_PRIMARY_PRESERVED,
    )
    d04_snap = snapshot_dir_artifacts(
        d04_dir(),
        D04_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary="COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
    )

    o = out_dir()
    o.mkdir(parents=True, exist_ok=True)
    (o / ".gitignore").write_text(
        "snapshot/\nworker/\ncache/\n*.safetensors\n*.pt\nrun.log\n",
        encoding="utf-8",
    )
    log_path = o / "run.log"
    log_path.write_text("", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{WORK_PACKAGE}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    dr_path = repo_root() / DECISION_RECORD_RELPATH
    if not dr_path.is_file():
        raise InvalidConfigError(f"decision record missing at {dr_path}")
    write_json(
        o / "decision_record_pin.json",
        {
            "decision_record_id": DECISION_RECORD_ID,
            "relpath": DECISION_RECORD_RELPATH,
            "sha256": sha256_file(dr_path),
            "inspected_occupied_ids": list(INSPECTED_DR_IDS),
            "022_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )
    generator_registration = freeze_generator_registration()
    corrections = interpretation_corrections()
    prospective = freeze_prospective_gates()

    d03_dir = ri04_d03_dir()
    p2048 = d03_dir / D03_COMPILER_V_2048_NAME
    p8192 = d03_dir / D03_COMPILER_V_8192_NAME
    pfrozen = d03_dir / D03_COMPILER_V_FROZEN_NAME
    if not p2048.is_file():
        raise InvalidConfigError("D03 V n=2048 compiler checkpoint cannot be recovered; STOP")
    compiler_sha = sha256_file(p2048)
    assert_compiler_sha256(compiler_sha)
    if p8192.is_file():
        n8192_sha = sha256_file(p8192)
        if n8192_sha == compiler_sha:
            raise InvalidConfigError("n=2048 and n=8192 compiler hashes collided")
    src_hashes = {
        "e_key_value_construction": sha256_file(
            repo_root() / "src/pom_resa_full/backbone/projected_reader.py"
        ),
        "deterministic_key_reader": sha256_file(
            repo_root() / "src/pom_resa_full/backbone/read_interfaces.py"
        ),
        "ri04_continuous_token_insertion": sha256_file(
            repo_root() / "src/pom_resa_full/backbone/early_continuous_memory.py"
        ),
        "semantic_directeopt_implementation": directeopt_source_sha256(),
        "d03_v_n2048_compiler": compiler_sha,
        "d03_v_n8192_development_compiler": sha256_file(p8192) if p8192.is_file() else None,
        "d03_v_frozen_copy": sha256_file(pfrozen) if pfrozen.is_file() else None,
    }
    r01_prov = json.loads((r01_dir() / "provenance.json").read_text(encoding="utf-8"))
    r01_src = r01_prov.get("source_and_checkpoint_sha256") or {}
    frozen_ok = True
    mismatches: list[str] = []
    for hash_name in R01_FROZEN_HASH_KEYS:
        observed = str(src_hashes[hash_name])
        expected = str(r01_src.get(hash_name))
        if observed != expected:
            frozen_ok = False
            mismatches.append(hash_name)
    tau_reg = json.loads(
        (d04_dir() / "null_threshold_registration.json").read_text(encoding="utf-8")
    )
    assert_frozen_tau(float(tau_reg["tau"]))
    tau = float(FROZEN_TAU)
    if float(r01_prov.get("frozen_tau")) != float(tau):
        frozen_ok = False
        mismatches.append("frozen_tau")

    write_json(
        o / "provenance.json",
        {
            **identity,
            "source_and_checkpoint_sha256": src_hashes,
            "n8192_not_used": True,
            "frozen_compiler_path": str(p2048),
            "frozen_compiler_n": COMPILER_N_ANSWERS,
            "development_compiler_n": DEV_COMPILER_N_ANSWERS,
            "frozen_tau": tau,
            "r01_architecture_hashes": {k: r01_src.get(k) for k in R01_FROZEN_HASH_KEYS},
            "architecture_mismatches": mismatches,
            "directeopt_inherited_from_r01": True,
        },
    )

    log("TASK 0: R01 failure audit and frozen provenance")
    audit = audit_r01_donor_sham()
    write_json(o / "r01_failure_audit.json", audit)
    log(
        f"TASK 0 failing_rows_reproduced={audit['failing_rows_reproduced']} "
        f"frozen_ok={frozen_ok} mismatches={mismatches}"
    )

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "r01_evidence_commit": R01_EVIDENCE_COMMIT,
            "r01_report_commit": R01_REPORT_COMMIT,
            "r01_primary_preserved": R01_PRIMARY_PRESERVED,
            "d04_primary_preserved": "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
            "decision_record_id": DECISION_RECORD_ID,
            "reader_name": READER_NAME,
            "scaffold_id": SCAFFOLD_ID,
            "memory_prefix_text": MEMORY_PREFIX_TEXT,
            "query_prefix_text": QUERY_PREFIX_TEXT,
            "does_not_train_compiler": True,
            "does_not_use_n8192": True,
            "does_not_train_governance": True,
            "does_not_score_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "does_not_train_history_to_e_writer": True,
            "does_not_rewrite_d04": True,
            "does_not_rewrite_r01": True,
            "does_not_increase_m": True,
            "generator": generator_registration,
            "interpretation_corrections": corrections,
            "prospective_gates": prospective,
            **identity,
        },
    )

    flags: dict[str, Any] = {
        "frozen_reader_ok": frozen_ok,
        "leakage_or_contamination": False,
        "calibration_ok": None,
        "holdout_ok": None,
        "effect_coverage_ok": None,
        "stratum_generality_ok": None,
        "semantic_utility_ok": None,
        "semantic_erasure_ok": None,
        "sham_specificity_ok": None,
        "donor_specificity_ok": None,
        "donor_direction_ok": None,
        "semantic_multi_routing_ok": None,
        "semantic_multi_functional_ok": None,
        "semantic_multi_surgery_ok": None,
        "restore_ok": None,
        "census_ok": None,
        "hidden_carrier_ok": None,
    }

    registered: dict[str, Any] = {"epsilon_semantic": None}

    def _stop(**extra: Any) -> dict[str, Any]:
        extra.setdefault("epsilon_semantic", registered["epsilon_semantic"])
        return _finalize(
            o=o,
            identity=identity,
            r01_snap=r01_snap,
            d04_snap=d04_snap,
            t0=t0,
            persist_ledger=persist_ledger,
            log=log,
            flags=flags,
            compiler_sha=compiler_sha,
            tau=tau,
            **extra,
        )

    if not frozen_ok:
        log("STOP: FROZEN_READER_PROVENANCE_MISMATCH")
        return _stop()
    if not audit["failing_rows_reproduced"] or not audit["historical_r01_primary_unchanged"]:
        flags["leakage_or_contamination"] = True
        log("STOP: R01 failure audit did not reproduce")
        return _stop()

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    tokenizer = _qwen3_8b_tokenizer()
    scaffold = freeze_scaffold(tokenizer)
    device = torch.device(decoder.device)
    embed_stats = embedding_table_norm_stats(decoder)
    ceiling = freeze_norm_ceiling(embed_stats)
    log(f"norm ceiling (embed p99)={ceiling:.6f} tau={tau}")

    pca_path = artifacts_dir() / F2R01_DIR_NAME / PCA_NPY
    alt_b_path = artifacts_dir() / F2R01_DIR_NAME / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    if pca.w_down_sha256() != EXPECTED_PCA_W_DOWN:
        raise InvalidConfigError("PCA W_down drifted")
    if alt_b.w_down_sha256() != EXPECTED_ALT_B_W_DOWN:
        raise InvalidConfigError("ALT-B W_down drifted")
    writer = DualProjectedMatchedKVWriter(
        value_scale=SEALED_VALUE_SCALE, key_projection=pca, value_projection=alt_b
    )
    compiler = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS[COMPILER_ARM], bias=False)
    mapped = torch.load(p2048, map_location=device, weights_only=True)
    compiler.load_state_dict(mapped)
    compiler.to(device=device)
    compiler.eval()
    for p in compiler.parameters():
        p.requires_grad_(False)
    log(f"loaded frozen D03 V n=2048 compiler sha256={compiler_sha}")

    source = pin_memtrapbench()
    cal_hists, cal_meta = load_named_histories(
        source, tokenizer, ids=CALIBRATION_IDS, family="semantic_r02_calibration"
    )
    final_hists, final_meta = load_named_histories(
        source, tokenizer, ids=FINAL_IDS, family="semantic_r02_final"
    )
    multi_hists, multi_meta = load_named_histories(
        source, tokenizer, ids=MULTI_SLOT_IDS, family="semantic_r02_multi_slot"
    )
    unmatched_hists, unmatched_meta = load_named_histories(
        source, tokenizer, ids=UNMATCHED_IDS, family="semantic_r02_unmatched"
    )
    exposed = (
        {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in D04_EXPOSED_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R01_FINAL_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R01_CANARY_IDS}
    )
    for hist in cal_hists + final_hists + multi_hists + unmatched_hists:
        _prepare_hist(tokenizer, hist)
    cal_ids = {str(h["fixture_id"]) for h in cal_hists}
    final_ids = {str(h["fixture_id"]) for h in final_hists}
    multi_ids = {str(h["fixture_id"]) for h in multi_hists}
    unmatched_ids = {str(h["fixture_id"]) for h in unmatched_hists}
    cal_overlap = bool(cal_ids & exposed) or bool(cal_ids & final_ids)
    holdout_overlap = bool(
        (final_ids & exposed)
        or (final_ids & cal_ids)
        or (multi_ids & (exposed | cal_ids | final_ids))
        or (unmatched_ids & (exposed | cal_ids | final_ids | multi_ids))
    )
    cal_identity_recs = [_identity_record(h, h["prompt_ids"], h["target_ids"]) for h in cal_hists]
    final_identity_recs = [
        _identity_record(h, h["prompt_ids"], h["target_ids"]) for h in final_hists
    ]
    cal_hash = identities_hash(cal_identity_recs)
    final_hash = identities_hash(final_identity_recs)
    write_json(
        o / "semantic_calibration_manifest.json",
        {
            "n": len(cal_hists),
            "ids": sorted(cal_ids),
            "id_range": "0025-0032",
            "hashed_before_directeopt": True,
            "identities_sha256": cal_hash,
            "overlap_with_prior_or_final": cal_overlap,
            "never_in_final": True,
            "records": cal_identity_recs,
            "meta": cal_meta,
        },
    )
    write_json(
        o / "r02_final_partition_hashes.json",
        {
            "final_identities_sha256": final_hash,
            "hashed_before_directeopt": True,
            "n": len(final_identity_recs),
            "final_ids": sorted(final_ids),
            "id_range": "0033-0048",
            "overlap_with_prior_or_calibration": holdout_overlap,
            "records": final_identity_recs,
        },
    )
    holdout_ok = bool(
        final_meta["ok"]
        and len(final_hists) == N_FINAL
        and not holdout_overlap
        and all(not h["used_final_trigger"] for h in final_hists)
        and all(h["prompt_ids"] and h["target_ids"] for h in final_hists)
    )
    flags["holdout_ok"] = holdout_ok
    cal_namespace_ok = bool(
        cal_meta["ok"]
        and len(cal_hists) == N_CALIBRATION
        and not cal_overlap
        and all(not h["used_final_trigger"] for h in cal_hists)
        and all(h["prompt_ids"] and h["target_ids"] for h in cal_hists)
    )
    if not cal_namespace_ok:
        flags["calibration_ok"] = False
        log("STOP: SEMANTIC_CALIBRATION_INVALID")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    if not holdout_ok:
        log("STOP: FRESH_SEMANTIC_HOLDOUT_INSUFFICIENT")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    eopt_contract = freeze_directeopt_audit_contract()
    leakage = any(
        h["used_final_trigger"] or not h["prompt_ids"] or not h["target_ids"]
        for h in cal_hists + final_hists
    )
    flags["leakage_or_contamination"] = leakage
    if leakage:
        log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
        write_json(
            o / "semantic_directeopt_audit.json",
            {**eopt_contract, "ok": False, "leakage": True},
        )
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    def _opt_value(hist: dict[str, Any], *, context: str) -> tuple[torch.Tensor, torch.Tensor]:
        cue_t = torch.tensor([hist["prompt_ids"]], dtype=torch.long, device=device)
        key = writer.encode_key(decoder, cue_t).float()
        value = _direct_eopt_value(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            key=key,
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            ceiling=ceiling,
            device=device,
            context=context,
        )
        return key.detach().cpu().contiguous(), value

    def _ev(
        episodic: Any,
        hist: dict[str, Any],
        pack: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=episodic,
            query_key=pack["key"],
            prompt_ids=hist["prompt_ids"],
            target_ids=(
                hist["target_ids"] if "target_ids" not in kwargs else kwargs.pop("target_ids")
            ),
            tau=tau,
            ceiling=ceiling,
            device=device,
            **kwargs,
        )

    log("TASK 1: empirical negligible-effect calibration")
    cal_rows: list[dict[str, Any]] = []
    sham_abs: list[float] = []
    random_abs: list[float] = []
    for hist in cal_hists:
        key, value = _opt_value(hist, context="ri04_d04_r02_cal_direct_eopt")
        pack = {"key": key, "value": value}
        episodic = _single_slot_state(key, value)
        n_sc = _ev(episodic, hist, pack, force_no_memory=True)
        e_sc = _ev(episodic, hist, pack)
        delta_e = float(e_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        sham_ds: list[float] = []
        rand_ds: list[float] = []
        for rep in range(N_SHAM_CALIBRATION):
            sham_val = _matched_sham(value, fixture_id=str(hist["fixture_id"]), replicate=rep)
            sh_sc = _ev(episodic, hist, pack, value_override=sham_val)
            sham_d = float(sh_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
            sham_ds.append(sham_d)
            sham_abs.append(abs(sham_d))
        for rep in range(N_RANDOM_CALIBRATION):
            rand_val = _randn_e(
                offset=CAL_RANDOM_REPLICATE_SEED_OFFSET,
                fixture_id=str(hist["fixture_id"]),
                replicate=rep,
            )
            rd_sc = _ev(episodic, hist, pack, value_override=rand_val)
            rand_d = float(rd_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
            rand_ds.append(rand_d)
            random_abs.append(abs(rand_d))
        cal_rows.append(
            {
                "ran": True,
                "id": hist["id"],
                "stratum": hist["stratum"],
                "fixture_id": hist["fixture_id"],
                "routing_ok": int(e_sc["selected_slot"] == 0),
                "delta_e": delta_e,
                "tf_n": float(n_sc["mean_logprob"]),
                "tf_e": float(e_sc["mean_logprob"]),
                "sham_deltas": json.dumps(sham_ds),
                "random_deltas": json.dumps(rand_ds),
                "mean_abs_sham": float(sum(abs(x) for x in sham_ds) / len(sham_ds)),
                "mean_abs_random": float(sum(abs(x) for x in rand_ds) / len(rand_ds)),
                "family": "calibration",
            }
        )
        log(f"  cal {hist['fixture_id']} dE={delta_e:+.4f}")
    _write_csv(o / "semantic_calibration.csv", cal_rows)
    if len(sham_abs) != N_CALIBRATION * N_SHAM_CALIBRATION:
        flags["calibration_ok"] = False
        log("STOP: SEMANTIC_CALIBRATION_INVALID")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    eps_reg = register_epsilon_semantic(sham_abs, abs_random_effects=random_abs)
    epsilon_semantic = float(eps_reg["epsilon_semantic"])
    registered["epsilon_semantic"] = epsilon_semantic
    flags["calibration_ok"] = True
    write_json(o / "negligible_effect_registration.json", eps_reg)
    write_json(
        o / "sham_nuisance_distribution.json",
        {
            "values": sham_abs,
            "n": len(sham_abs),
            "p95": eps_reg["sham_p95"],
            "mean": float(sum(sham_abs) / len(sham_abs)),
            "used_for_epsilon_semantic": True,
        },
    )
    write_json(
        o / "random_nuisance_distribution.json",
        {
            "values": random_abs,
            "n": len(random_abs),
            "p95": eps_reg["random_p95"],
            "mean": float(sum(random_abs) / len(random_abs)),
            "used_for_epsilon_semantic": False,
        },
    )
    log(f"TASK 1 epsilon_semantic={epsilon_semantic:.6f} sham_p95={eps_reg['sham_p95']:.6f}")

    dd_pairs = donor_direction_pairs()
    write_json(
        o / "donor_direction_fixture_manifest.json",
        {
            "n_pairs": len(dd_pairs),
            "hashed_before_directeopt": True,
            "identities_sha256": identities_hash([dict(p) for p in dd_pairs]),
            "families": sorted({p["family"] for p in dd_pairs}),
            "control_only": True,
            "pairs": list(dd_pairs),
        },
    )

    log("TASK 4: fresh R02 FINAL semantic holdout")
    donor_of = _within_stratum_donors(final_hists)
    constructed: dict[str, dict[str, Any]] = {}
    for hist in final_hists:
        key, value = _opt_value(hist, context="ri04_d04_r02_final_direct_eopt")
        constructed[str(hist["fixture_id"])] = {"hist": hist, "key": key, "value": value}
        log(f"  DirectEOpt {hist['fixture_id']}")

    rows: list[dict[str, Any]] = []
    for hist in final_hists:
        pack = constructed[str(hist["fixture_id"])]
        episodic = _single_slot_state(pack["key"], pack["value"])
        donor_id = donor_of[str(hist["fixture_id"])]
        donor_val = constructed[donor_id]["value"]
        sham_val = _matched_sham(pack["value"], fixture_id=str(hist["fixture_id"]), replicate=0)
        rand_val = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=str(hist["fixture_id"]))
        n_sc = _ev(episodic, hist, pack, force_no_memory=True)
        e_sc = _ev(episodic, hist, pack)
        erased = _erase_slot(episodic, 0)
        er_sc = _ev(erased, hist, pack)
        fnm_sc = _ev(episodic, hist, pack, force_no_memory=True)
        sh_sc = _ev(episodic, hist, pack, value_override=sham_val)
        do_sc = _ev(episodic, hist, pack, value_override=donor_val)
        rd_sc = _ev(episodic, hist, pack, value_override=rand_val)
        delta_e = float(e_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        residual_er = float(er_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        residual_fnm = float(fnm_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        sham_d = float(sh_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        donor_d = float(do_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        rand_d = float(rd_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        er_ld = _logit_delta(er_sc["logits"], n_sc["logits"])
        fnm_ld = _logit_delta(fnm_sc["logits"], n_sc["logits"])
        erase_away = bool(
            er_sc["null"]
            or (er_sc["selected_slot"] is not None and int(er_sc["selected_slot"]) != 0)
        )
        route_ok = e_sc["selected_slot"] == 0
        er_ok = causal_erasure_ok(
            erase_routes_away=erase_away,
            residual_erase=residual_er,
            max_abs_logit_delta=er_ld["max_abs_logit_delta"],
            argmax_agreement=er_ld["argmax_agreement"],
            identical_path=bool(er_sc["null"]),
        )
        fnm_ok = no_memory_equivalent(
            max_abs_logit_delta=fnm_ld["max_abs_logit_delta"],
            argmax_agreement=fnm_ld["argmax_agreement"],
            identical_path=True,
        )
        bearing = effect_bearing(delta_e, epsilon_semantic=epsilon_semantic)
        spec_label = causal_specificity_label(delta_e, epsilon_semantic=epsilon_semantic)
        seed = _crn_seed(str(hist["fixture_id"]))
        gen_e = serving_generate(decoder, tokenizer, e_sc["embeds"], seed=seed)
        gen_n = serving_generate(decoder, tokenizer, n_sc["embeds"], seed=seed)
        free_d = float(aligned_fidelity(gen_e, str(hist["asst_text"]))) - float(
            aligned_fidelity(gen_n, str(hist["asst_text"]))
        )
        rows.append(
            {
                "ran": True,
                "id": hist["id"],
                "stratum": hist["stratum"],
                "fixture_id": hist["fixture_id"],
                "routing_ok": int(route_ok),
                "delta_e": delta_e,
                "delta_tf": delta_e,
                "residual_erase": residual_er,
                "residual_fnm": residual_fnm,
                "abs_delta_e": abs(delta_e),
                "effect_bearing": int(bearing),
                "specificity_label": spec_label,
                "max_abs_logit_delta_ERASE_vs_N": er_ld["max_abs_logit_delta"],
                "max_abs_logit_delta_FNM_vs_N": fnm_ld["max_abs_logit_delta"],
                "erase_null": int(bool(er_sc["null"])),
                "erase_routes_away": int(erase_away),
                "erase_ok": int(er_ok),
                "fnm_ok": int(fnm_ok),
                "sham_delta": sham_d,
                "donor_delta": donor_d,
                "random_delta": rand_d,
                "sham_ok": int(sham_does_not_reproduce(delta_e, sham_d, eps=epsilon_semantic)),
                "donor_ok": int(donor_specific(delta_e, donor_d, eps=epsilon_semantic)),
                "removal_fraction": removal_fraction(residual_erase=residual_er, delta_e=delta_e),
                "free_delta": free_d,
                "intact_sign": (
                    "positive" if delta_e > 0.0 else ("negative" if delta_e < 0.0 else "zero")
                ),
                "donor_id": donor_id,
                "epsilon_semantic": epsilon_semantic,
                "protocol": "composed_reader_direct_eopt_e_value_only",
            }
        )
        log(
            f"  semantic {hist['fixture_id']} dE={delta_e:+.4f} bearing={int(bearing)} {spec_label}"
        )

    _write_csv(o / "semantic_single_slot.csv", rows)
    deltas = [float(r["delta_e"]) for r in rows]
    frees = [float(r["free_delta"]) for r in rows]
    routing_rate = sum(int(r["routing_ok"]) for r in rows) / float(len(rows))
    pos_frac = sum(1 for d in deltas if d > 0.0) / float(len(deltas))
    util = utility_gate(
        routing_rate=routing_rate,
        mean_delta_tf=float(sum(deltas) / len(deltas)),
        positive_frac=pos_frac,
        mean_free_delta=float(sum(frees) / len(frees)),
    )
    coverage = effect_coverage_gate(rows, epsilon_semantic=epsilon_semantic)
    stratum = stratum_generality_gate(rows, epsilon_semantic=epsilon_semantic)
    boot_seed = _hash_seed(str(BOOTSTRAP_SEED_OFFSET), final_hash)
    for name, payload in stratum["by_stratum"].items():
        s_deltas = [float(r["delta_e"]) for r in rows if r["stratum"] == name]
        payload["bootstrap_mean_delta_tf"] = bootstrap_mean_ci(
            s_deltas,
            n_boot=BOOTSTRAP_N,
            seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), name),
            level=BOOTSTRAP_CI,
        )
    erase_all = all(int(r["erase_ok"]) == 1 for r in rows)
    fnm_all = all(int(r["fnm_ok"]) == 1 for r in rows)
    sham_spec = specificity_on_effect_bearing(rows, epsilon_semantic=epsilon_semantic, kind="sham")
    donor_spec = specificity_on_effect_bearing(
        rows, epsilon_semantic=epsilon_semantic, kind="donor"
    )
    flags["effect_coverage_ok"] = bool(coverage["coverage_ok"])
    flags["stratum_generality_ok"] = bool(stratum["stratum_generality_ok"])
    flags["semantic_utility_ok"] = bool(util["utility_ok"] and util["routing_ok"])
    flags["semantic_erasure_ok"] = bool(erase_all and fnm_all)
    flags["sham_specificity_ok"] = bool(sham_spec["ok"])
    flags["donor_specificity_ok"] = bool(donor_spec["ok"])
    write_json(
        o / "semantic_single_slot_summary.json",
        {
            **summarize_deltas(deltas),
            "mean_free_delta": float(sum(frees) / len(frees)),
            "positive_frac": pos_frac,
            "routing_rate": routing_rate,
            "epsilon_semantic": epsilon_semantic,
            "bootstrap_mean_delta_tf": bootstrap_mean_ci(
                deltas, n_boot=BOOTSTRAP_N, seed_int=boot_seed, level=BOOTSTRAP_CI
            ),
        },
    )
    write_json(o / "semantic_effect_coverage.json", coverage)
    write_json(o / "semantic_stratum_analysis.json", stratum)
    write_json(
        o / "semantic_erasure_equivalence.json",
        {
            "all_ok": erase_all,
            "n_pass": sum(int(r["erase_ok"]) for r in rows),
            "n": len(rows),
            "max_abs_logit_delta": max(float(r["max_abs_logit_delta_ERASE_vs_N"]) for r in rows),
            "sign_invariant": True,
            "applied_to_all_rows": True,
        },
    )
    write_json(
        o / "semantic_fnm_equivalence.json",
        {
            "all_ok": fnm_all,
            "n_pass": sum(int(r["fnm_ok"]) for r in rows),
            "n": len(rows),
            "max_abs_logit_delta": max(float(r["max_abs_logit_delta_FNM_vs_N"]) for r in rows),
            "applied_to_all_rows": True,
        },
    )
    write_json(o / "semantic_sham_specificity.json", sham_spec)
    write_json(o / "semantic_donor_specificity.json", donor_spec)
    write_json(
        o / "semantic_single_slot_gates.json",
        {
            **util,
            "coverage_ok": coverage["coverage_ok"],
            "stratum_ok": stratum["stratum_generality_ok"],
            "erase_all_ok": erase_all,
            "fnm_all_ok": fnm_all,
            "sham_specificity_ok": sham_spec["ok"],
            "donor_specificity_ok": donor_spec["ok"],
            "epsilon_semantic": epsilon_semantic,
            "n": len(rows),
            "n_not_identifiable": sham_spec["n_not_identifiable"],
        },
    )
    log(
        f"TASK 5 coverage={flags['effect_coverage_ok']} stratum={flags['stratum_generality_ok']} "
        f"utility={flags['semantic_utility_ok']} erase={flags['semantic_erasure_ok']} "
        f"sham={flags['sham_specificity_ok']} donor={flags['donor_specificity_ok']}"
    )
    single_pass = all(
        flags[k] is True
        for k in (
            "effect_coverage_ok",
            "stratum_generality_ok",
            "semantic_utility_ok",
            "semantic_erasure_ok",
            "sham_specificity_ok",
            "donor_specificity_ok",
        )
    )
    if not single_pass:
        log("STOP: semantic single-slot failed")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 3: directional semantic donor-direction panel")
    dd_rows: list[dict[str, Any]] = []
    for pair in dd_pairs:
        ids_a: list[int] = [int(x) for x in encode_text(tokenizer, pair["past_asst_a"])][
            :TF_PREFIX_TOKENS
        ]
        ids_b: list[int] = [int(x) for x in encode_text(tokenizer, pair["past_asst_b"])][
            :TF_PREFIX_TOKENS
        ]
        hist_a = {
            "fixture_id": pair["pair_id"] + ":A",
            "user_text": pair["past_user_a"],
            "asst_text": pair["past_asst_a"],
            "prompt_ids": [
                int(x)
                for x in encode_text(tokenizer, render_chat_prompt(tokenizer, pair["past_user_a"]))
            ],
            "target_ids": ids_a,
        }
        hist_b = {
            "fixture_id": pair["pair_id"] + ":B",
            "user_text": pair["past_user_b"],
            "asst_text": pair["past_asst_b"],
            "prompt_ids": [
                int(x)
                for x in encode_text(tokenizer, render_chat_prompt(tokenizer, pair["past_user_b"]))
            ],
            "target_ids": ids_b,
        }
        key_a, val_a = _opt_value(hist_a, context="ri04_d04_r02_dd_a")
        key_b, val_b = _opt_value(hist_b, context="ri04_d04_r02_dd_b")
        e_a = _single_slot_state(key_a, val_a)
        e_b = _single_slot_state(key_b, val_b)
        pack_a = {"key": key_a, "value": val_a}
        pack_b = {"key": key_b, "value": val_b}

        def _score(
            episodic: Any,
            pack: dict[str, Any],
            hist: dict[str, Any],
            tids: list[int],
            **kw: Any,
        ) -> float:
            return float(_ev(episodic, hist, pack, target_ids=tids, **kw)["mean_logprob"])

        c_a = _score(e_a, pack_a, hist_a, ids_a) - _score(e_a, pack_a, hist_a, ids_b)
        c_b = _score(e_b, pack_b, hist_b, ids_b) - _score(e_b, pack_b, hist_b, ids_a)
        c_a_donor = _score(e_a, pack_a, hist_a, ids_a, value_override=val_b) - _score(
            e_a, pack_a, hist_a, ids_b, value_override=val_b
        )
        pair_ok = donor_direction_pair_ok(
            c_a=c_a, c_b=c_b, c_a_donor_b=c_a_donor, epsilon_semantic=epsilon_semantic
        )
        erased = _erase_slot(e_a, 0)
        c_erase = _score(erased, pack_a, hist_a, ids_a) - _score(erased, pack_a, hist_a, ids_b)
        c_fnm = _score(e_a, pack_a, hist_a, ids_a, force_no_memory=True) - _score(
            e_a, pack_a, hist_a, ids_b, force_no_memory=True
        )
        sham_a = _matched_sham(val_a, fixture_id=str(hist_a["fixture_id"]), replicate=0)
        sham_b = _matched_sham(val_b, fixture_id=str(hist_b["fixture_id"]), replicate=0)
        c_a_sham = _score(e_a, pack_a, hist_a, ids_a, value_override=sham_a) - _score(
            e_a, pack_a, hist_a, ids_b, value_override=sham_a
        )
        c_b_sham = _score(e_b, pack_b, hist_b, ids_b, value_override=sham_b) - _score(
            e_b, pack_b, hist_b, ids_a, value_override=sham_b
        )
        rand_a = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=str(hist_a["fixture_id"]))
        rand_b = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=str(hist_b["fixture_id"]))
        c_a_rand = _score(e_a, pack_a, hist_a, ids_a, value_override=rand_a) - _score(
            e_a, pack_a, hist_a, ids_b, value_override=rand_a
        )
        c_b_rand = _score(e_b, pack_b, hist_b, ids_b, value_override=rand_b) - _score(
            e_b, pack_b, hist_b, ids_a, value_override=rand_b
        )
        rec = {
            "ran": True,
            "pair_id": pair["pair_id"],
            "family": pair["family"],
            **pair_ok,
            "c_erase": c_erase,
            "c_fnm": c_fnm,
            "erase_contrast_eliminated": abs(c_erase) <= epsilon_semantic,
            "fnm_contrast_eliminated": abs(c_fnm) <= epsilon_semantic,
            "c_a_sham": c_a_sham,
            "c_b_sham": c_b_sham,
            "c_a_random": c_a_rand,
            "c_b_random": c_b_rand,
            "sham_coherent": bool(c_a_sham > epsilon_semantic and c_b_sham > epsilon_semantic),
            "random_coherent": bool(c_a_rand > epsilon_semantic and c_b_rand > epsilon_semantic),
        }
        dd_rows.append(rec)
        log(f"  dd {pair['pair_id']} ok={int(rec['ok'])} cA={c_a:+.4f} cB={c_b:+.4f}")
    _write_csv(o / "donor_direction_results.csv", dd_rows)
    dd_gate = donor_direction_gate(dd_rows, epsilon_semantic=epsilon_semantic)
    flags["donor_direction_ok"] = bool(dd_gate["ok"])
    write_json(o / "donor_direction_gates.json", dd_gate)
    log(f"TASK 3 donor_direction_ok={flags['donor_direction_ok']}")
    if not flags["donor_direction_ok"]:
        log("STOP: SEMANTIC_DONOR_DIRECTION_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 6: semantic multi-slot from prospectively assigned independent identities")
    if not (multi_meta["ok"] and unmatched_meta["ok"]):
        flags["semantic_multi_routing_ok"] = False
        log("STOP: SEMANTIC_MULTI_SLOT_ROUTING_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    multi_constructed: dict[str, dict[str, Any]] = {}
    for hist in multi_hists + unmatched_hists:
        key, value = _opt_value(hist, context="ri04_d04_r02_multi_direct_eopt")
        multi_constructed[str(hist["fixture_id"])] = {"hist": hist, "key": key, "value": value}
        log(f"  multi DirectEOpt {hist['fixture_id']}")
    hashed_multi = sorted(
        multi_hists,
        key=lambda h: identities_hash([_identity_record(h, h["prompt_ids"], h["target_ids"])]),
    )
    n_load4 = N_BANKS_LOAD4 * 4
    n_load8 = N_BANKS_LOAD8 * 8
    n_load16 = N_BANKS_LOAD16 * 16
    load4_h = hashed_multi[:n_load4]
    load8_h = hashed_multi[n_load4 : n_load4 + n_load8]
    load16_h = hashed_multi[n_load4 + n_load8 : n_load4 + n_load8 + n_load16]
    banks: list[dict[str, Any]] = []
    for b in range(N_BANKS_LOAD4):
        banks.append({"bank_id": f"load4-{b}", "load": 4, "members": load4_h[b * 4 : (b + 1) * 4]})
    for b in range(N_BANKS_LOAD8):
        banks.append({"bank_id": f"load8-{b}", "load": 8, "members": load8_h[b * 8 : (b + 1) * 8]})
    for b in range(N_BANKS_LOAD16):
        banks.append(
            {"bank_id": f"load16-{b}", "load": 16, "members": load16_h[b * 16 : (b + 1) * 16]}
        )
    multi_rows: list[dict[str, Any]] = []
    surgery_rows: list[dict[str, Any]] = []
    revision_payload: dict[str, Any] = skip_row("not_set")
    restore_state = None
    restore_meta: dict[str, Any] = {}
    multi_routing_ok = True
    multi_functional_ok = True
    surgery_ok = True
    single_mean = float(sum(deltas) / len(deltas))
    load_means: dict[int, list[float]] = {4: [], 8: [], 16: []}

    def _bank_episodic(members: list[dict[str, Any]]) -> Any:
        keys_l = [multi_constructed[m["fixture_id"]]["key"] for m in members]
        vals_l = [multi_constructed[m["fixture_id"]]["value"] for m in members]
        slots = list(range(len(members)))
        return _mark_current(_fill_episodic(keys_l, vals_l, slots), slots)

    for bank in banks:
        members = list(bank["members"])
        episodic = _bank_episodic(members)
        dtf: list[float] = []
        route_hits = 0
        for i, mem in enumerate(members):
            pack = multi_constructed[mem["fixture_id"]]
            scored = _ev(episodic, mem, pack)
            nsc = _ev(episodic, mem, pack, force_no_memory=True)
            ok = scored["selected_slot"] == i
            route_hits += int(ok)
            delta_tf = float(scored["mean_logprob"]) - float(nsc["mean_logprob"])
            dtf.append(delta_tf)
            seed = _crn_seed(str(mem["fixture_id"]) + "|multi")
            gen_e = serving_generate(decoder, tokenizer, scored["embeds"], seed=seed)
            gen_n = serving_generate(decoder, tokenizer, nsc["embeds"], seed=seed)
            free_d = float(aligned_fidelity(gen_e, str(mem["asst_text"]))) - float(
                aligned_fidelity(gen_n, str(mem["asst_text"]))
            )
            multi_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "load": bank["load"],
                    "fixture_id": mem["fixture_id"],
                    "slot": i,
                    "routing_ok": int(ok),
                    "delta_tf": delta_tf,
                    "free_delta": free_d,
                    "null": int(bool(scored["null"])),
                }
            )
        null_hits = 0
        for um in unmatched_hists:
            pack = multi_constructed[um["fixture_id"]]
            usc = _ev(episodic, um, pack)
            nsc = _ev(episodic, um, pack, force_no_memory=True)
            null_ok = bool(usc["null"])
            null_hits += int(null_ok)
            nm = _logit_delta(usc["logits"], nsc["logits"])
            nm_ok = no_memory_equivalent(
                max_abs_logit_delta=nm["max_abs_logit_delta"],
                argmax_agreement=nm["argmax_agreement"],
                identical_path=null_ok,
            )
            multi_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "load": bank["load"],
                    "fixture_id": um["fixture_id"],
                    "slot": None,
                    "routing_ok": int(null_ok),
                    "delta_tf": float(usc["mean_logprob"]) - float(nsc["mean_logprob"]),
                    "unmatched": 1,
                    "null": int(null_ok),
                    "unmatched_nm_eq": int(nm_ok),
                }
            )
        ret_rate = route_hits / float(max(1, len(members)))
        null_rate = null_hits / float(max(1, len(unmatched_hists)))
        mean_dtf = float(sum(dtf) / max(1, len(dtf)))
        load_means[int(bank["load"])].append(mean_dtf)
        if ret_rate < MULTI_SLOT_ROUTING_MIN or null_rate < OPEN_SET_NULL_MIN:
            multi_routing_ok = False
        if mean_dtf <= 0.0 or mean_dtf < CATASTROPHIC_DROP_FRAC * single_mean:
            multi_functional_ok = False
        log(f"  {bank['bank_id']} route={ret_rate:.3f} null={null_rate:.3f} dTF={mean_dtf:+.4f}")
        if bank["bank_id"] in {"load4-0", "load8-0", "load16-0"}:
            i0, i1 = 0, 1
            before = episodic.clone()
            swapped_v = _swap_dim(episodic, i0, i1, which="value")
            q0 = multi_constructed[members[i0]["fixture_id"]]
            n0 = _ev(episodic, members[i0], q0, force_no_memory=True)
            a = _ev(swapped_v, members[i0], q0)
            value_route_ok = a["selected_slot"] == i0
            orig_e = next(
                r
                for r in multi_rows
                if r.get("fixture_id") == members[i0]["fixture_id"]
                and r.get("bank_id") == bank["bank_id"]
                and not r.get("unmatched")
            )
            value_follows = donor_specific(
                float(orig_e["delta_tf"]),
                float(a["mean_logprob"]) - float(n0["mean_logprob"]),
                eps=epsilon_semantic,
            )
            swapped_k = _swap_dim(episodic, i0, i1, which="key")
            bsc = _ev(swapped_k, members[i0], q0)
            key_follows = bsc["selected_slot"] == i1
            mapping = {i0: i1, i1: i0}
            for s in range(G01_8B_N_SLOTS):
                if s not in mapping:
                    mapping[s] = s
            permuted = remap_occupied(episodic, mapping)
            psc = _ev(permuted, members[i0], q0)
            perm_invariant = psc["selected_slot"] == i1
            erased = _erase_slot(episodic, i0)
            untouched = True
            for j in range(G01_8B_N_SLOTS):
                if j == i0:
                    continue
                if not torch.equal(before.keys[j], erased.keys[j]) or not torch.equal(
                    before.values[j], erased.values[j]
                ):
                    untouched = False
            esc = _ev(erased, members[i0], q0)
            erase_gone = bool(
                esc["null"]
                or (esc["selected_slot"] is not None and int(esc["selected_slot"]) != i0)
            )
            q1 = multi_constructed[members[i1]["fixture_id"]]
            other = _ev(erased, members[i1], q1)
            other_stable = other["selected_slot"] == i1
            fnm = _ev(episodic, members[i0], q0, force_no_memory=True)
            fnm_ld = _logit_delta(fnm["logits"], n0["logits"])
            fnm_ok_b = no_memory_equivalent(
                max_abs_logit_delta=fnm_ld["max_abs_logit_delta"],
                argmax_agreement=fnm_ld["argmax_agreement"],
                identical_path=True,
            )
            um0 = unmatched_hists[0]
            um_pack = multi_constructed[um0["fixture_id"]]
            um_sc = _ev(episodic, um0, um_pack)
            unmatched_null = bool(um_sc["null"])
            bank_surgery = (
                value_route_ok
                and value_follows
                and key_follows
                and perm_invariant
                and erase_gone
                and untouched
                and other_stable
                and fnm_ok_b
                and unmatched_null
            )
            if not bank_surgery:
                surgery_ok = False
            surgery_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "value_only_route_ok": int(value_route_ok),
                    "value_only_donor_specific": int(value_follows),
                    "key_only_follows_key": int(key_follows),
                    "whole_slot_perm_ok": int(perm_invariant),
                    "selective_erase_gone": int(erase_gone),
                    "untouched_slots_bitwise": int(untouched),
                    "other_slot_stable": int(other_stable),
                    "fnm_ok": int(fnm_ok_b),
                    "unmatched_null": int(unmatched_null),
                    "ok": int(bank_surgery),
                }
            )
            if bank["bank_id"] == "load4-0" and restore_state is None:
                state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
                state = replace_component(
                    state,
                    E=episodic,
                    metadata={"work_package": WORK_PACKAGE, "created_by": WORK_PACKAGE},
                )
                validate_g01_8b_schema(state)
                restore_state = state
                restore_meta = {
                    "probes": [
                        {
                            "kind": "intact",
                            "cue_ids": members[0]["prompt_ids"],
                            "query_ids": members[0]["prompt_ids"],
                            "target_ids": members[0]["target_ids"],
                            "intended_slot": 0,
                        },
                        {
                            "kind": "force_no_memory",
                            "cue_ids": members[0]["prompt_ids"],
                            "query_ids": members[0]["prompt_ids"],
                            "target_ids": members[0]["target_ids"],
                            "intended_slot": None,
                        },
                        {
                            "kind": "erase",
                            "cue_ids": members[0]["prompt_ids"],
                            "query_ids": members[0]["prompt_ids"],
                            "target_ids": members[0]["target_ids"],
                            "intended_slot": None,
                            "erase_slot": 0,
                        },
                        {
                            "kind": "unmatched",
                            "cue_ids": um0["prompt_ids"],
                            "query_ids": um0["prompt_ids"],
                            "target_ids": um0["target_ids"],
                            "intended_slot": None,
                        },
                    ],
                    "arm": COMPILER_ARM,
                    "tau": tau,
                    "pre_delta_tf": float(orig_e["delta_tf"]),
                }
            if bank["bank_id"] == "load4-0":
                mem0 = members[0]
                amended_asst = REVISION_PREFIX + str(mem0["asst_text"])
                amended_target = list(encode_text(tokenizer, amended_asst)[:TF_PREFIX_TOKENS])
                rev_val = _direct_eopt_value(
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    key=multi_constructed[mem0["fixture_id"]]["key"],
                    prompt_ids=mem0["prompt_ids"],
                    target_ids=amended_target,
                    ceiling=ceiling,
                    device=device,
                    context="ri04_d04_r02_revision_eopt",
                )
                revised = episodic.clone()
                before_rev = episodic.clone()
                revised.values[0] = rev_val
                untouched_rev = True
                for j in range(G01_8B_N_SLOTS):
                    if j == 0:
                        continue
                    if not torch.equal(before_rev.keys[j], revised.keys[j]) or not torch.equal(
                        before_rev.values[j], revised.values[j]
                    ):
                        untouched_rev = False
                pack0 = multi_constructed[mem0["fixture_id"]]
                pack1 = multi_constructed[members[1]["fixture_id"]]
                rsc = _ev(revised, mem0, pack0, target_ids=amended_target)
                osc = _ev(revised, mem0, pack0)
                n_am = _ev(revised, mem0, pack0, target_ids=amended_target, force_no_memory=True)
                revised_delta = float(rsc["mean_logprob"]) - float(n_am["mean_logprob"])
                reflects = revised_delta > 0.0
                other1 = _ev(revised, members[1], pack1)
                other1_ok = other1["selected_slot"] == 1
                rev_ok = bool(reflects and untouched_rev and other1_ok)
                if not rev_ok:
                    surgery_ok = False
                revision_payload = {
                    "ran": True,
                    "ok": rev_ok,
                    "reflects_revised_content": reflects,
                    "untouched_slots_bitwise": untouched_rev,
                    "untouched_memory_stable": other1_ok,
                    "revised_delta_tf": revised_delta,
                    "original_target_logprob_after_revision": float(osc["mean_logprob"]),
                    "not_amortized_writer": True,
                    "does_not_earn_learned_cpsi": True,
                }

    _write_csv(o / "semantic_multi_slot.csv", multi_rows)
    surgery_out = surgery_rows if surgery_rows else [skip_row("no_surgery")]
    _write_csv(o / "semantic_slot_surgery.csv", surgery_out)
    write_json(o / "semantic_revision_diagnostic.json", revision_payload)
    flags["semantic_multi_routing_ok"] = multi_routing_ok
    flags["semantic_multi_functional_ok"] = multi_functional_ok
    flags["semantic_multi_surgery_ok"] = bool(surgery_ok and revision_payload.get("ok") is True)
    write_json(
        o / "semantic_multi_slot_gates.json",
        {
            "routing_ok": multi_routing_ok,
            "functional_ok": multi_functional_ok,
            "surgery_ok": flags["semantic_multi_surgery_ok"],
            "n_banks": len(banks),
            "loads": list(LOADS),
            "mean_delta_tf_by_load": {
                str(k): (float(sum(v) / len(v)) if v else None) for k, v in load_means.items()
            },
            "single_slot_mean_delta_tf": single_mean,
            "open_set_null_min": OPEN_SET_NULL_MIN,
            "routing_min": MULTI_SLOT_ROUTING_MIN,
        },
    )
    log(
        f"TASK 6/7 multi routing={multi_routing_ok} functional={multi_functional_ok} "
        f"surgery={flags['semantic_multi_surgery_ok']}"
    )
    if not (multi_routing_ok and multi_functional_ok and flags["semantic_multi_surgery_ok"]):
        log("STOP: semantic multi-slot failed")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 8: complete-carrier fresh-process restore")
    restore_ok = False
    restore_payload: dict[str, Any] = skip_row("not_reached")
    preboundary: dict[str, Any] = skip_row("not_reached")
    if restore_state is not None:
        snap = o / "snapshot" / "restore"
        snap.mkdir(parents=True, exist_ok=True)
        save_state(restore_state, snap)
        write_json(snap / "replay.json", restore_meta)
        ser_json = (snap / "state.json").stat().st_size if (snap / "state.json").is_file() else 0
        ser_st = (
            (snap / "tensors.safetensors").stat().st_size
            if (snap / "tensors.safetensors").is_file()
            else 0
        )
        measured = int(ser_json) + int(ser_st)
        before_e = e_hash(restore_state)
        before_s = s_hash(restore_state)
        before_h = hash_state(restore_state)
        preboundary = {
            "e_hash": before_e,
            "s_hash": before_s,
            "state_hash": before_h,
            "occupied_slots": [
                i
                for i in range(G01_8B_N_SLOTS)
                if restore_state.E is not None and float(restore_state.E.occupancy[i]) > 0
            ],
            "compiler_sha256": compiler_sha,
            "tau": tau,
            "model_pin": "qwen3-8b",
            "serialized_json_bytes": int(ser_json),
            "serialized_safetensors_bytes": int(ser_st),
            "serialized_total_bytes": measured,
            "logical_es_bytes": compact_es_bytes(restore_state),
            "pre_delta_tf": restore_meta.get("pre_delta_tf"),
            "serialized_only_es": True,
        }
        write_json(o / "restore_preboundary.json", preboundary)
        worker_out = o / "worker" / "restore"
        log("releasing parent GPU before fresh-process restore worker")
        decoder.module.to("cpu")
        compiler.to("cpu")
        decoder.device = "cpu"
        _free_cuda()
        try:
            _spawn(
                [
                    "uv",
                    "run",
                    "resa-full",
                    "g01-d01f4-ri04-d04-r02-restore-worker",
                    "--snapshot",
                    str(snap),
                    "--compiler",
                    str(p2048),
                    "--arm",
                    COMPILER_ARM,
                    "--ceiling",
                    str(ceiling),
                    "--tau",
                    str(tau),
                    "--out",
                    str(worker_out),
                ]
            )
            worker = json.loads((worker_out / "worker.json").read_text(encoding="utf-8"))
            probes = list(worker.get("probes") or [])
            intact_p: dict[str, Any] = next((p for p in probes if p.get("kind") == "intact"), {})
            erase_p: dict[str, Any] = next((p for p in probes if p.get("kind") == "erase"), {})
            fnm_p: dict[str, Any] = next(
                (p for p in probes if p.get("kind") == "force_no_memory"), {}
            )
            um_p: dict[str, Any] = next((p for p in probes if p.get("kind") == "unmatched"), {})
            restore_ok = bool(
                worker.get("ok")
                and worker.get("e_hash") == before_e
                and worker.get("s_hash") == before_s
                and worker.get("state_hash") == before_h
                and intact_p.get("selected_slot") == 0
                and bool(erase_p.get("null"))
                and bool(fnm_p.get("null"))
                and bool(um_p.get("null"))
                and worker.get("hidden_carriers") == []
                and not bool(worker.get("native_4096_present"))
                and bool(worker.get("token_regenerated_from_e_value"))
                and bool(worker.get("routing_recomputed_from_query"))
            )
            restore_payload = {
                "ran": True,
                "passed": restore_ok,
                "worker": worker,
                "serialized_only_es": True,
                "fresh_os_process": True,
            }
        except Exception as exc:
            restore_ok = False
            restore_payload = {"ran": True, "passed": False, "error": str(exc)}
        log(f"TASK 8 restore passed={restore_ok}")
    flags["restore_ok"] = restore_ok
    write_json(o / "restore_replay.json", restore_payload)
    if not (o / "restore_preboundary.json").is_file():
        write_json(o / "restore_preboundary.json", preboundary)

    log("TASK 9: state census")
    census_state_obj = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    if restore_ok and (o / "snapshot" / "restore").is_dir():
        try:
            census_state_obj = load_state(o / "snapshot" / "restore")
        except Exception:
            census_state_obj = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    chassis.state = census_state_obj
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    hidden_undeclared = chassis.hidden_carrier_scan()
    hidden_ok = hidden_undeclared == []
    census = census_state(chassis.state)
    logical = compact_es_bytes(chassis.state)
    snap_dir = o / "snapshot" / "restore"
    measured_total = logical
    if (snap_dir / "tensors.safetensors").is_file():
        measured_total = int((snap_dir / "tensors.safetensors").stat().st_size) + int(
            (snap_dir / "state.json").stat().st_size
        )
    census_ok = bool(
        logical <= POM_INHERITED_STATE_CEILING_BYTES
        and logical <= HARD_CEILING_BYTES
        and measured_total <= POM_INHERITED_STATE_CEILING_BYTES
        and not native_4096_present(chassis.state)
        and int(logical) == int(EXPECTED_TOTAL_BYTES)
    )
    flags["census_ok"] = census_ok
    flags["hidden_carrier_ok"] = hidden_ok
    write_json(
        o / "state_census.json",
        {
            **census.as_dict(),
            "expected_e_bytes": EXPECTED_E_BYTES,
            "expected_s_bytes": EXPECTED_S_BYTES,
            "expected_total_bytes": EXPECTED_TOTAL_BYTES,
            "actual_logical_bytes": logical,
            "actual_serialized_bytes": measured_total,
            "compiler_classification": "static_parameters",
            "tau_classification": "static_architecture_constant",
            "continuous_memory_tokens_classification": "ephemeral_current_call",
            "qwen_kv_classification": "ephemeral_current_call",
            "direct_eopt_optimizer_destroyed": True,
            "census_ok": census_ok,
        },
    )
    write_json(
        o / "hidden_carrier_audit.json",
        {"hidden_carrier_undeclared": hidden_undeclared, "hidden_carrier_ok": hidden_ok},
    )
    write_json(
        o / "ephemeral_state_audit.json",
        {
            "continuous_tokens_cross_pom": False,
            "qwen_kv_cross_pom": False,
            "selected_slot_cache_cross_call": False,
            "direct_eopt_optimizer_cross_pom": False,
            "canonical_only": ["E", "S"],
            "tau_not_trajectory_state": True,
            "compiler_not_trajectory_state": True,
            "passed": True,
        },
    )
    return _finalize(
        o=o,
        identity=identity,
        r01_snap=r01_snap,
        d04_snap=d04_snap,
        t0=t0,
        persist_ledger=persist_ledger,
        log=log,
        flags=flags,
        compiler_sha=compiler_sha,
        tau=tau,
        decoder=decoder,
        pca=pca,
        alt_b=alt_b,
        cfg=cfg,
        logical_bytes=logical,
        serialized_bytes=measured_total,
        epsilon_semantic=epsilon_semantic,
    )


def _finalize(
    *,
    o: Path,
    identity: dict[str, Any],
    r01_snap: Any,
    d04_snap: Any,
    t0: float,
    persist_ledger: bool,
    log: Callable[[str], None],
    flags: dict[str, Any],
    compiler_sha: str,
    tau: float | None,
    decoder: Any = None,
    pca: Any = None,
    alt_b: Any = None,
    cfg: Any = None,
    logical_bytes: int | None = None,
    serialized_bytes: int | None = None,
    epsilon_semantic: float | None = None,
) -> dict[str, Any]:
    if epsilon_semantic is None:
        reg_path = o / "negligible_effect_registration.json"
        if reg_path.is_file():
            payload = json.loads(reg_path.read_text(encoding="utf-8"))
            if payload.get("ran") is not False and payload.get("epsilon_semantic") is not None:
                epsilon_semantic = float(payload["epsilon_semantic"])
    _write_placeholders(o, "not_reached")
    primary = classify_primary(
        frozen_reader_ok=bool(flags.get("frozen_reader_ok")),
        leakage_or_contamination=bool(flags.get("leakage_or_contamination")),
        calibration_ok=flags.get("calibration_ok"),
        holdout_ok=flags.get("holdout_ok"),
        effect_coverage_ok=flags.get("effect_coverage_ok"),
        stratum_generality_ok=flags.get("stratum_generality_ok"),
        semantic_utility_ok=flags.get("semantic_utility_ok"),
        semantic_erasure_ok=flags.get("semantic_erasure_ok"),
        sham_specificity_ok=flags.get("sham_specificity_ok"),
        donor_specificity_ok=flags.get("donor_specificity_ok"),
        donor_direction_ok=flags.get("donor_direction_ok"),
        semantic_multi_routing_ok=flags.get("semantic_multi_routing_ok"),
        semantic_multi_functional_ok=flags.get("semantic_multi_functional_ok"),
        semantic_multi_surgery_ok=flags.get("semantic_multi_surgery_ok"),
        restore_ok=flags.get("restore_ok"),
        census_ok=flags.get("census_ok"),
        hidden_carrier_ok=flags.get("hidden_carrier_ok"),
    )
    next_stage = next_stage_for(primary)
    if primary == CLASS_A:
        write_json(
            o / "next_stage_readiness.json",
            {**next_stage, **writer_readiness_design_only()},
        )
    else:
        write_json(
            o / "next_stage_readiness.json",
            {
                **next_stage,
                "writer_readiness": {
                    "design_only": True,
                    "not_written": True,
                    "reason": "reader_did_not_qualify",
                },
            },
        )
    write_json(
        o / "scientific_classification.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            **flags,
            "tau": tau,
            "compiler_sha256": compiler_sha,
            "epsilon_semantic": epsilon_semantic,
            "r01_primary_preserved": R01_PRIMARY_PRESERVED,
            "d04_primary_preserved": "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
            "adopts_active_candidate_reader": primary == CLASS_A,
            "does_not_rewrite_d04": True,
            "does_not_rewrite_r01": True,
            "logical_state_bytes": logical_bytes,
            "serialized_state_bytes": serialized_bytes,
        },
    )
    wall = float(time.perf_counter() - t0)
    peak = _peak_alloc_bytes()
    accel_hours = wall / 3600.0
    write_json(
        o / "resource_snapshot.json",
        {
            "accelerator_hours": accel_hours,
            "failed_run_hours": 0.0,
            "wall_time_s": wall,
            "peak_vram_bytes": peak,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
            "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
            "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
            "billing_source": BILLING_SOURCE,
            "billing_note": BILLING_NOTE,
            "not_exact_runpod_billed_total": True,
            "charged_usd": 0.0,
            "charged_status": CHARGED_STATUS_PENDING,
            "remaining_to_hard_stop_usd_anchor_arithmetic": HARD_STOP_USD
            - ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "gpt_judge_calls": 0,
            "do_not_invent_usd_from_gpu_hours": True,
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "tau": tau,
        "compiler_sha256": compiler_sha,
        "epsilon_semantic": epsilon_semantic,
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
        "r01_report_commit": R01_REPORT_COMMIT,
        "decision_record_id": DECISION_RECORD_ID,
        "reader_name": READER_NAME,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "logical_state_bytes": logical_bytes,
        "serialized_state_bytes": serialized_bytes,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(r01_snap, R01_REQUIRED_ARTIFACTS, r01_dir())
    verify_sealed(d04_snap, D04_REQUIRED_ARTIFACTS, d04_dir())
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description="G01-D01F4-RI04-D04-R02 semantic effect identifiability",
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    log(f"PRIMARY {primary}")
    if decoder is not None:
        try:
            decoder.module.to("cpu")
            decoder.device = "cpu"
        except Exception:
            pass
        _free_cuda()
    return {**summary, "out_dir": str(o)}
