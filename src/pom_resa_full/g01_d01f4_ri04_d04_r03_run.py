"""Executable body of G01-D01F4-RI04-D04-R03."""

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
    assemble_inputs_embeds,
    embedding_table_norm_stats,
    freeze_norm_ceiling,
    freeze_scaffold,
    last_token_logits_from_embeds,
    mean_logprob_from_embeds,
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
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    CANARY_IDS as R01_CANARY_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    D04_EXPOSED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    FINAL_IDS as R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    CALIBRATION_IDS as R02_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FINAL_IDS as R02_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    MULTI_SLOT_IDS as R02_MULTI_SLOT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    UNMATCHED_IDS as R02_UNMATCHED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    CALIBRATION_IDS,
    CATASTROPHIC_DROP_FRAC,
    COMPACT_ROUTING_MIN,
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    DEV_COMPILER_N_ANSWERS,
    DEVELOPMENT_IDS,
    DIAGNOSIS_C,
    DIAGNOSTIC_STRATA,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FINAL_IDS,
    FINAL_ROUTING_MIN,
    FROZEN_TAU,
    LOADS,
    MULTI_SLOT_IDS,
    MULTI_SLOT_ROUTING_MIN,
    N_BANKS_LOAD4,
    N_BANKS_LOAD8,
    N_BANKS_LOAD16,
    N_CALIBRATION,
    N_DEVELOPMENT,
    N_FINAL,
    N_N_REPEAT,
    N_RANDOM_CALIBRATION,
    N_SHAM_CALIBRATION,
    OPEN_SET_NULL_MIN,
    POM_INHERITED_STATE_CEILING_BYTES,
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
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    DIRECT_TOKEN_LR,
    DIRECT_TOKEN_STEPS,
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
from pom_resa_full.g01_d01f4_ri04_d04_r01 import D04_REQUIRED_ARTIFACTS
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
from pom_resa_full.g01_d01f4_ri04_d04_r03 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_G,
    D04_DIR_NAME,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    R01_EVIDENCE_COMMIT,
    R01_PRIMARY,
    R02_EVIDENCE_COMMIT,
    R02_FROZEN_HASH_KEYS,
    R02_PRIMARY_PRESERVED,
    R02_REPORT_COMMIT,
    R02_REQUIRED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    apply_state_preserving_sham,
    assert_compiler_sha256,
    assert_firewalls,
    assert_frozen_tau,
    assert_r03_provenance,
    audit_r02_sham_semantics,
    bootstrap_mean_ci,
    causal_erasure_ok,
    ci_excludes_negligible,
    classify_primary,
    clone_episodic,
    compiler_readiness_design_only,
    d04_dir,
    directeopt_source_sha256,
    donor_direction_gate,
    donor_direction_pair_ok,
    freeze_directeopt_audit_contract,
    freeze_prospective_gates,
    freeze_valid_sham_definition,
    identities_hash,
    interpretation_corrections,
    next_stage_for,
    no_memory_equivalent,
    oracle_source_sha256,
    out_dir,
    r02_dir,
    register_epsilon_semantic,
    reject_undeclared_restore_fields,
    ri04_d03_dir,
    skip_row,
    stratum_generality,
    summarize_deltas,
    utility_gate,
    writer_readiness_design_only,
)
from pom_resa_full.g01_d01f4_ri04_run import optimize_payload, serving_generate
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


def _write_placeholders(o: Path, reason: str) -> None:
    placeholder = skip_row(reason)
    csv_names = (
        "sham_handling_noise.csv",
        "no_memory_repeat_noise.csv",
        "semantic_oracle_development.csv",
        "semantic_compact_development.csv",
        "donor_direction_results.csv",
        "semantic_final.csv",
        "semantic_multi_slot.csv",
        "semantic_slot_surgery.csv",
    )
    json_names = (
        "r03_calibration_manifest.json",
        "negligible_effect_registration.json",
        "semantic_localization_manifest.json",
        "semantic_oracle_gates.json",
        "semantic_compact_gates.json",
        "semantic_stratum_localization.json",
        "donor_direction_fixture_manifest.json",
        "donor_direction_gates.json",
        "r03_final_partition_hashes.json",
        "semantic_final_summary.json",
        "semantic_final_strata.json",
        "semantic_final_controls.json",
        "semantic_final_gates.json",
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


def _eval_oracle(
    decoder: Any,
    scaffold: Any,
    payload: torch.Tensor | None,
    hist: dict[str, Any],
    *,
    ceiling: float,
    include_memory: bool,
) -> dict[str, Any]:
    embeds = assemble_inputs_embeds(
        decoder,
        scaffold,
        payload if include_memory else None,
        hist["prompt_ids"],
        include_memory=include_memory,
        ceiling=ceiling,
    )
    tf = mean_logprob_from_embeds(decoder, embeds, hist["target_ids"])
    logits = last_token_logits_from_embeds(decoder, embeds, allow_grad=False)
    return {
        "selected_slot": 0 if include_memory and payload is not None else None,
        "null": not include_memory,
        "mean_logprob": float(tf["mean_logprob"]),
        "logits": logits.detach().cpu(),
        "embeds": embeds.detach(),
    }


def run_g01_d01f4_ri04_d04_r03(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_r03_provenance()
    assert_firewalls()
    r02_snap = snapshot_dir_artifacts(
        r02_dir(),
        R02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=R02_PRIMARY_PRESERVED,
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
            "023_not_free": True,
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
        "direct_m1_semantic_oracle_implementation": oracle_source_sha256(),
        "d03_v_n2048_compiler": compiler_sha,
        "d03_v_n8192_development_compiler": sha256_file(p8192) if p8192.is_file() else None,
        "d03_v_frozen_copy": sha256_file(pfrozen) if pfrozen.is_file() else None,
    }
    r02_prov = json.loads((r02_dir() / "provenance.json").read_text(encoding="utf-8"))
    r02_src = r02_prov.get("source_and_checkpoint_sha256") or {}
    frozen_ok = True
    mismatches: list[str] = []
    for hash_name in R02_FROZEN_HASH_KEYS:
        observed = str(src_hashes[hash_name])
        expected = str(r02_src.get(hash_name))
        if observed != expected:
            frozen_ok = False
            mismatches.append(hash_name)
    tau_reg = json.loads(
        (d04_dir() / "null_threshold_registration.json").read_text(encoding="utf-8")
    )
    assert_frozen_tau(float(tau_reg["tau"]))
    tau = float(FROZEN_TAU)
    if float(r02_prov.get("frozen_tau")) != float(tau):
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
            "r02_architecture_hashes": {k: r02_src.get(k) for k in R02_FROZEN_HASH_KEYS},
            "architecture_mismatches": mismatches,
            "directeopt_inherited_from_r01": True,
            "oracle_inherited_from_ri04": True,
        },
    )

    log("TASK 1: R02 sham semantics audit")
    audit = audit_r02_sham_semantics()
    write_json(o / "r02_sham_semantics_audit.json", audit)
    log(f"TASK 1 diagnosis={audit['diagnosis']} frozen_ok={frozen_ok}")

    log("TASK 2: POM-conforming sham definition")
    sham_def = freeze_valid_sham_definition()
    write_json(o / "sham_definition_registration.json", sham_def)

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "r02_evidence_commit": R02_EVIDENCE_COMMIT,
            "r02_report_commit": R02_REPORT_COMMIT,
            "r02_primary_preserved": R02_PRIMARY_PRESERVED,
            "r01_evidence_commit": R01_EVIDENCE_COMMIT,
            "r01_primary_preserved": R01_PRIMARY,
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
            "does_not_train_context_distillation": True,
            "does_not_rewrite_d04": True,
            "does_not_rewrite_r01": True,
            "does_not_rewrite_r02": True,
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
        "sham_diagnosis": audit["diagnosis"],
        "sham_definition_ok": bool(sham_def["ok"]),
        "sham_handling_stable": None,
        "oracle_ok": None,
        "compact_ok": None,
        "donor_direction_ok": None,
        "final_utility_ok": None,
        "final_generality_ok": None,
        "final_identifiability_ok": None,
        "final_causal_ok": None,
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
            r02_snap=r02_snap,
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
    if audit["diagnosis"] == DIAGNOSIS_C or not audit["historical_r02_primary_unchanged"]:
        log("STOP: R02_SHAM_CALIBRATION_DIAGNOSIS_NOT_REPRODUCED")
        return _stop()
    if not sham_def["ok"]:
        log("STOP: SHAM_CONTROL_IMPLEMENTATION_MISMATCH")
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
        source, tokenizer, ids=CALIBRATION_IDS, family="semantic_r03_calibration"
    )
    dev_hists, dev_meta = load_named_histories(
        source, tokenizer, ids=DEVELOPMENT_IDS, family="semantic_r03_development"
    )
    final_hists, final_meta = load_named_histories(
        source, tokenizer, ids=FINAL_IDS, family="semantic_r03_final"
    )
    multi_hists, multi_meta = load_named_histories(
        source, tokenizer, ids=MULTI_SLOT_IDS, family="semantic_r03_multi_slot"
    )
    unmatched_hists, unmatched_meta = load_named_histories(
        source, tokenizer, ids=UNMATCHED_IDS, family="semantic_r03_unmatched"
    )
    exposed = (
        {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in D04_EXPOSED_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R01_FINAL_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R01_CANARY_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_CALIBRATION_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_FINAL_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_MULTI_SLOT_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_UNMATCHED_IDS}
    )
    for hist in cal_hists + dev_hists + final_hists + multi_hists + unmatched_hists:
        _prepare_hist(tokenizer, hist)
    cal_ids = {str(h["fixture_id"]) for h in cal_hists}
    dev_ids = {str(h["fixture_id"]) for h in dev_hists}
    final_ids = {str(h["fixture_id"]) for h in final_hists}
    overlap = bool(
        (cal_ids & exposed)
        or (dev_ids & exposed)
        or (final_ids & exposed)
        or (cal_ids & dev_ids)
        or (cal_ids & final_ids)
        or (dev_ids & final_ids)
    )
    leakage = any(
        h["used_final_trigger"] or not h["prompt_ids"] or not h["target_ids"]
        for h in cal_hists + dev_hists + final_hists
    )
    flags["leakage_or_contamination"] = bool(leakage or overlap)
    cal_identity_recs = [_identity_record(h, h["prompt_ids"], h["target_ids"]) for h in cal_hists]
    dev_identity_recs = [_identity_record(h, h["prompt_ids"], h["target_ids"]) for h in dev_hists]
    final_identity_recs = [
        _identity_record(h, h["prompt_ids"], h["target_ids"]) for h in final_hists
    ]
    write_json(
        o / "r03_calibration_manifest.json",
        {
            "n": len(cal_hists),
            "ids": sorted(cal_ids),
            "id_range": "0073-0080",
            "hashed_before_directeopt": True,
            "identities_sha256": identities_hash(cal_identity_recs),
            "overlap_with_prior_or_final": overlap,
            "never_in_final": True,
            "records": cal_identity_recs,
            "meta": cal_meta,
        },
    )
    write_json(
        o / "semantic_localization_manifest.json",
        {
            "n": len(dev_hists),
            "ids": sorted(dev_ids),
            "id_range": "0081-0088",
            "hashed_before_scoring": True,
            "identities_sha256": identities_hash(dev_identity_recs),
            "oracle_and_compact_share_identical_fixtures": True,
            "records": dev_identity_recs,
            "meta": dev_meta,
        },
    )
    write_json(
        o / "r03_final_partition_hashes.json",
        {
            "final_identities_sha256": identities_hash(final_identity_recs),
            "hashed_before_directeopt": True,
            "n": len(final_identity_recs),
            "final_ids": sorted(final_ids),
            "id_range": "0089-0104",
            "records": final_identity_recs,
        },
    )
    dd_pairs = donor_direction_pairs()
    write_json(
        o / "donor_direction_fixture_manifest.json",
        {
            "control_only": True,
            "reused_r02_unscored_templates": True,
            "n_pairs": len(dd_pairs),
            "hashed_before_directeopt": True,
            "identities_sha256": identities_hash(list(dd_pairs)),
            "pairs": list(dd_pairs),
        },
    )
    if flags["leakage_or_contamination"] or not cal_meta["ok"] or len(cal_hists) != N_CALIBRATION:
        log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    eopt_contract = freeze_directeopt_audit_contract()
    _ = eopt_contract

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

    log("TASK 3: correct nuisance / negligible-effect calibration")
    sham_e_abs: list[float] = []
    nrep_abs: list[float] = []
    sham_n_abs: list[float] = []
    random_n_abs: list[float] = []
    sham_rows: list[dict[str, Any]] = []
    nrep_rows: list[dict[str, Any]] = []
    hash_ok = True
    for hist in cal_hists:
        key, value = _opt_value(hist, context="ri04_d04_r03_cal_direct_eopt")
        pack = {"key": key, "value": value}
        episodic = _single_slot_state(key, value)
        n_ref = _ev(episodic, hist, pack, force_no_memory=True)
        e_sc = _ev(episodic, hist, pack)
        tf_n = float(n_ref["mean_logprob"])
        tf_e = float(e_sc["mean_logprob"])
        for rep in range(N_SHAM_CALIBRATION):
            sham_ep, report = apply_state_preserving_sham(
                episodic, sham_pair_id=f"{hist['fixture_id']}:{rep}"
            )
            hash_ok = hash_ok and bool(report["preserves_canonical_e"])
            sh_sc = _ev(sham_ep, hist, pack)
            sham_e = abs(float(sh_sc["mean_logprob"]) - tf_e)
            sham_n = abs(float(sh_sc["mean_logprob"]) - tf_n)
            sham_e_abs.append(sham_e)
            sham_n_abs.append(sham_n)
            sham_rows.append(
                {
                    "ran": True,
                    "fixture_id": hist["fixture_id"],
                    "replicate": rep,
                    "abs_tf_sham_minus_tf_e": sham_e,
                    "abs_tf_sham_minus_tf_n_not_used": sham_n,
                    "preserves_e": int(report["preserves_canonical_e"]),
                }
            )
        for rep in range(N_N_REPEAT):
            n_rep = _ev(episodic, hist, pack, force_no_memory=True)
            noise = abs(float(n_rep["mean_logprob"]) - tf_n)
            nrep_abs.append(noise)
            nrep_rows.append(
                {
                    "ran": True,
                    "fixture_id": hist["fixture_id"],
                    "replicate": rep,
                    "abs_tf_n_repeat_minus_tf_n": noise,
                }
            )
        for rep in range(N_RANDOM_CALIBRATION):
            rand_val = _randn_e(
                offset=RANDOM_E_SEED_OFFSET, fixture_id=str(hist["fixture_id"]), replicate=rep
            )
            rd = _ev(episodic, hist, pack, value_override=rand_val)
            random_n_abs.append(abs(float(rd["mean_logprob"]) - tf_n))
        log(f"  cal {hist['fixture_id']} dE={tf_e - tf_n:+.4f}")
    _write_csv(o / "sham_handling_noise.csv", sham_rows)
    _write_csv(o / "no_memory_repeat_noise.csv", nrep_rows)
    if not hash_ok or len(sham_e_abs) != N_CALIBRATION * N_SHAM_CALIBRATION:
        flags["sham_handling_stable"] = False
        log("STOP: SEMANTIC_SHAM_HANDLING_UNSTABLE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    eps_reg = register_epsilon_semantic(
        sham_e_abs,
        n_repeat_noise=nrep_abs,
        sham_minus_n=sham_n_abs,
        random_minus_n=random_n_abs,
    )
    write_json(o / "negligible_effect_registration.json", eps_reg)
    epsilon_semantic = float(eps_reg["epsilon_semantic"])
    registered["epsilon_semantic"] = epsilon_semantic
    flags["sham_handling_stable"] = not bool(eps_reg["unstable"])
    log(
        f"TASK 3 epsilon_semantic={epsilon_semantic:.6f} "
        f"sham_e_p95={eps_reg['sham_handling']['p95']:.6f} "
        f"nrep_p95={eps_reg['no_memory_repeat']['p95']:.6f}"
    )
    if not flags["sham_handling_stable"]:
        log("STOP: SEMANTIC_SHAM_HANDLING_UNSTABLE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    if not (dev_meta["ok"] and len(dev_hists) == N_DEVELOPMENT):
        flags["leakage_or_contamination"] = True
        log("STOP: development holdout insufficient")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 4/5: direct M=1 oracle development ceiling")
    oracle_rows: list[dict[str, Any]] = []
    compact_rows: list[dict[str, Any]] = []
    donor_of = _within_stratum_donors(dev_hists)
    for hist in dev_hists:
        seed = _hash_seed("oracle", str(hist["fixture_id"]))
        payload, _traces = optimize_payload(
            decoder,
            scaffold,
            hist["prompt_ids"],
            hist["target_ids"],
            m=1,
            ceiling=ceiling,
            seed=seed,
            steps=DIRECT_TOKEN_STEPS,
            lr=DIRECT_TOKEN_LR,
        )
        n_sc = _eval_oracle(decoder, scaffold, payload, hist, ceiling=ceiling, include_memory=False)
        e_sc = _eval_oracle(decoder, scaffold, payload, hist, ceiling=ceiling, include_memory=True)
        sham_sc = _eval_oracle(
            decoder, scaffold, payload.clone(), hist, ceiling=ceiling, include_memory=True
        )
        er_sc = n_sc
        fnm_sc = _eval_oracle(
            decoder, scaffold, payload, hist, ceiling=ceiling, include_memory=False
        )
        delta = float(e_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        sham_e = abs(float(sham_sc["mean_logprob"]) - float(e_sc["mean_logprob"]))
        er_ld = _logit_delta(er_sc["logits"], n_sc["logits"])
        fnm_ld = _logit_delta(fnm_sc["logits"], n_sc["logits"])
        erase_ok = causal_erasure_ok(
            erase_routes_away=True,
            residual_erase=0.0,
            max_abs_logit_delta=er_ld["max_abs_logit_delta"],
            argmax_agreement=er_ld["argmax_agreement"],
            identical_path=True,
        )
        fnm_ok = no_memory_equivalent(
            max_abs_logit_delta=fnm_ld["max_abs_logit_delta"],
            argmax_agreement=fnm_ld["argmax_agreement"],
            identical_path=True,
        )
        seed_g = _crn_seed(str(hist["fixture_id"]) + "|oracle")
        gen_e = serving_generate(decoder, tokenizer, e_sc["embeds"], seed=seed_g)
        gen_n = serving_generate(decoder, tokenizer, n_sc["embeds"], seed=seed_g)
        free_d = float(aligned_fidelity(gen_e, str(hist["asst_text"]))) - float(
            aligned_fidelity(gen_n, str(hist["asst_text"]))
        )
        oracle_rows.append(
            {
                "ran": True,
                "id": hist["id"],
                "stratum": hist["stratum"],
                "fixture_id": hist["fixture_id"],
                "routing_ok": 1,
                "delta_tf": delta,
                "free_delta": free_d,
                "effect_sign": "positive" if delta > 0 else "negative",
                "abs_delta": abs(delta),
                "erase_ok": int(erase_ok),
                "fnm_ok": int(fnm_ok),
                "sham_handling": sham_e,
                "sham_preserves": int(sham_e <= epsilon_semantic),
                "paraphrase_robustness": "not_established",
            }
        )
        log(f"  oracle {hist['fixture_id']} dTF={delta:+.4f}")

    o_deltas = [float(r["delta_tf"]) for r in oracle_rows]
    o_frees = [float(r["free_delta"]) for r in oracle_rows]
    o_util = utility_gate(
        routing_rate=None,
        mean_delta_tf=float(sum(o_deltas) / len(o_deltas)),
        positive_frac=float(sum(1 for d in o_deltas if d > 0) / len(o_deltas)),
        mean_free_delta=float(sum(o_frees) / len(o_frees)),
        routing_min=None,
    )
    o_strat = stratum_generality(oracle_rows)
    o_erase = all(int(r["erase_ok"]) == 1 for r in oracle_rows)
    o_fnm = all(int(r["fnm_ok"]) == 1 for r in oracle_rows)
    o_sham = all(int(r["sham_preserves"]) == 1 for r in oracle_rows)
    oracle_ok = bool(
        o_util["utility_ok"] and o_strat["stratum_generality_ok"] and o_erase and o_fnm and o_sham
    )
    flags["oracle_ok"] = oracle_ok
    _write_csv(o / "semantic_oracle_development.csv", oracle_rows)
    write_json(
        o / "semantic_oracle_gates.json",
        {
            "utility": o_util,
            "stratum": o_strat,
            "erase_ok": o_erase,
            "fnm_ok": o_fnm,
            "sham_preserves": o_sham,
            "ok": oracle_ok,
        },
    )
    log(f"TASK 5 oracle_ok={oracle_ok} mean={o_util['mean_delta_tf']:+.4f}")
    if not oracle_ok:
        write_json(
            o / "semantic_stratum_localization.json",
            {"oracle": o_strat, "compact": skip_row("not_reached")},
        )
        log("STOP: SEMANTIC_ORACLE_GENERALITY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 6: compact-E development generality")
    packs: dict[str, dict[str, Any]] = {}
    for hist in dev_hists:
        key, value = _opt_value(hist, context="ri04_d04_r03_dev_direct_eopt")
        packs[str(hist["fixture_id"])] = {"key": key, "value": value, "hist": hist}
        log(f"  compact DirectEOpt {hist['fixture_id']}")
    for hist in dev_hists:
        pack = packs[str(hist["fixture_id"])]
        episodic = _single_slot_state(pack["key"], pack["value"])
        n_sc = _ev(episodic, hist, pack, force_no_memory=True)
        e_sc = _ev(episodic, hist, pack)
        sham_ep, report = apply_state_preserving_sham(episodic, sham_pair_id=hist["fixture_id"])
        sh_sc = _ev(sham_ep, hist, pack)
        er_ep = _erase_slot(episodic, 0)
        er_sc = _ev(er_ep, hist, pack)
        fnm_sc = _ev(episodic, hist, pack, force_no_memory=True)
        donor_id = donor_of[str(hist["fixture_id"])]
        donor_val = packs[donor_id]["value"]
        do_sc = _ev(episodic, hist, pack, value_override=donor_val)
        rand_val = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=str(hist["fixture_id"]))
        rd_sc = _ev(episodic, hist, pack, value_override=rand_val)
        delta = float(e_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        sham_e = abs(float(sh_sc["mean_logprob"]) - float(e_sc["mean_logprob"]))
        er_ld = _logit_delta(er_sc["logits"], n_sc["logits"])
        fnm_ld = _logit_delta(fnm_sc["logits"], n_sc["logits"])
        selected = er_sc["selected_slot"]
        erase_away = bool(er_sc["null"] or (selected is not None and int(selected) != 0))
        erase_ok = causal_erasure_ok(
            erase_routes_away=erase_away,
            residual_erase=float(er_sc["mean_logprob"]) - float(n_sc["mean_logprob"]),
            max_abs_logit_delta=er_ld["max_abs_logit_delta"],
            argmax_agreement=er_ld["argmax_agreement"],
            identical_path=bool(er_sc["null"]),
        )
        fnm_ok = no_memory_equivalent(
            max_abs_logit_delta=fnm_ld["max_abs_logit_delta"],
            argmax_agreement=fnm_ld["argmax_agreement"],
            identical_path=True,
        )
        seed_g = _crn_seed(str(hist["fixture_id"]) + "|compact")
        gen_e = serving_generate(decoder, tokenizer, e_sc["embeds"], seed=seed_g)
        gen_n = serving_generate(decoder, tokenizer, n_sc["embeds"], seed=seed_g)
        free_d = float(aligned_fidelity(gen_e, str(hist["asst_text"]))) - float(
            aligned_fidelity(gen_n, str(hist["asst_text"]))
        )
        compact_rows.append(
            {
                "ran": True,
                "id": hist["id"],
                "stratum": hist["stratum"],
                "fixture_id": hist["fixture_id"],
                "routing_ok": int(e_sc["selected_slot"] == 0),
                "delta_tf": delta,
                "free_delta": free_d,
                "erase_ok": int(erase_ok),
                "fnm_ok": int(fnm_ok),
                "sham_handling": sham_e,
                "sham_preserves": int(
                    sham_e <= epsilon_semantic and report["preserves_canonical_e"]
                ),
                "donor_delta": float(do_sc["mean_logprob"]) - float(n_sc["mean_logprob"]),
                "random_delta": float(rd_sc["mean_logprob"]) - float(n_sc["mean_logprob"]),
                "donor_id": donor_id,
            }
        )
        log(f"  compact {hist['fixture_id']} dTF={delta:+.4f}")
    c_deltas = [float(r["delta_tf"]) for r in compact_rows]
    c_frees = [float(r["free_delta"]) for r in compact_rows]
    routing = float(sum(int(r["routing_ok"]) for r in compact_rows) / len(compact_rows))
    c_util = utility_gate(
        routing_rate=routing,
        mean_delta_tf=float(sum(c_deltas) / len(c_deltas)),
        positive_frac=float(sum(1 for d in c_deltas if d > 0) / len(c_deltas)),
        mean_free_delta=float(sum(c_frees) / len(c_frees)),
        routing_min=COMPACT_ROUTING_MIN,
    )
    c_strat = stratum_generality(compact_rows)
    c_ci = bootstrap_mean_ci(
        c_deltas, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "dev")
    )
    ident_ok = ci_excludes_negligible(c_ci, epsilon_semantic=epsilon_semantic)
    c_erase = all(int(r["erase_ok"]) == 1 for r in compact_rows)
    c_fnm = all(int(r["fnm_ok"]) == 1 for r in compact_rows)
    c_sham = all(int(r["sham_preserves"]) == 1 for r in compact_rows)
    compact_ok = bool(
        c_util["utility_ok"]
        and c_strat["stratum_generality_ok"]
        and ident_ok
        and c_erase
        and c_fnm
        and c_sham
    )
    flags["compact_ok"] = compact_ok
    _write_csv(o / "semantic_compact_development.csv", compact_rows)
    write_json(
        o / "semantic_compact_gates.json",
        {
            "utility": c_util,
            "stratum": c_strat,
            "bootstrap_mean_ci": c_ci,
            "identifiability_ok": ident_ok,
            "erase_ok": c_erase,
            "fnm_ok": c_fnm,
            "sham_preserves": c_sham,
            "ok": compact_ok,
            "epsilon_semantic": epsilon_semantic,
        },
    )
    write_json(
        o / "semantic_stratum_localization.json",
        {"oracle": o_strat, "compact": c_strat, "identical_fixtures": True},
    )
    log(f"TASK 6 compact_ok={compact_ok} mean={c_util['mean_delta_tf']:+.4f} ident={ident_ok}")
    if not compact_ok:
        log("STOP: SEMANTIC_COMPACT_COMPILER_GENERALITY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 7: directional donor panel (R02 unscored templates)")
    dd_rows: list[dict[str, Any]] = []
    for pair in dd_pairs:
        ids_a = list(encode_text(tokenizer, pair["past_asst_a"]))[:TF_PREFIX_TOKENS]
        ids_b = list(encode_text(tokenizer, pair["past_asst_b"]))[:TF_PREFIX_TOKENS]
        hist_a = {
            "fixture_id": pair["pair_id"] + ":A",
            "user_text": pair["past_user_a"],
            "asst_text": pair["past_asst_a"],
            "prompt_ids": list(
                encode_text(tokenizer, render_chat_prompt(tokenizer, pair["past_user_a"]))
            ),
            "target_ids": ids_a,
        }
        hist_b = {
            "fixture_id": pair["pair_id"] + ":B",
            "user_text": pair["past_user_b"],
            "asst_text": pair["past_asst_b"],
            "prompt_ids": list(
                encode_text(tokenizer, render_chat_prompt(tokenizer, pair["past_user_b"]))
            ),
            "target_ids": ids_b,
        }
        key_a, val_a = _opt_value(hist_a, context="ri04_d04_r03_dd_a")
        key_b, val_b = _opt_value(hist_b, context="ri04_d04_r03_dd_b")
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
        erase_contrast = _score(erased, pack_a, hist_a, ids_a) - _score(
            erased, pack_a, hist_a, ids_b
        )
        fnm_contrast = _score(e_a, pack_a, hist_a, ids_a, force_no_memory=True) - _score(
            e_a, pack_a, hist_a, ids_b, force_no_memory=True
        )
        sham_ep, _rep = apply_state_preserving_sham(e_a, sham_pair_id=str(hist_a["fixture_id"]))
        c_a_sham = _score(sham_ep, pack_a, hist_a, ids_a) - _score(sham_ep, pack_a, hist_a, ids_b)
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
            "c_a": c_a,
            "c_b": c_b,
            "c_a_donor_b": c_a_donor,
            "c_erase": erase_contrast,
            "c_fnm": fnm_contrast,
            "erase_contrast_eliminated": abs(erase_contrast) <= epsilon_semantic,
            "fnm_contrast_eliminated": abs(fnm_contrast) <= epsilon_semantic,
            "sham_preserves_contrast": abs(c_a_sham - c_a) <= epsilon_semantic,
            "c_a_random": c_a_rand,
            "c_b_random": c_b_rand,
            "random_coherent": bool(c_a_rand > epsilon_semantic and c_b_rand > epsilon_semantic),
        }
        dd_rows.append(rec)
        log(f"  dd {pair['pair_id']} ok={int(rec['ok'])}")
    _write_csv(o / "donor_direction_results.csv", dd_rows)
    dd_gate = donor_direction_gate(dd_rows, epsilon_semantic=epsilon_semantic)
    flags["donor_direction_ok"] = bool(dd_gate["ok"])
    write_json(o / "donor_direction_gates.json", dd_gate)
    if not flags["donor_direction_ok"]:
        log("STOP: SEMANTIC_DONOR_DIRECTION_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 8: fresh FINAL compact-E qualification")
    if not (final_meta["ok"] and len(final_hists) == N_FINAL):
        flags["leakage_or_contamination"] = True
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    final_rows: list[dict[str, Any]] = []
    final_donor = _within_stratum_donors(final_hists)
    final_packs: dict[str, dict[str, Any]] = {}
    for hist in final_hists:
        key, value = _opt_value(hist, context="ri04_d04_r03_final_direct_eopt")
        final_packs[str(hist["fixture_id"])] = {"key": key, "value": value}
        log(f"  final DirectEOpt {hist['fixture_id']}")
    for hist in final_hists:
        pack = final_packs[str(hist["fixture_id"])]
        episodic = _single_slot_state(pack["key"], pack["value"])
        n_sc = _ev(episodic, hist, pack, force_no_memory=True)
        e_sc = _ev(episodic, hist, pack)
        sham_ep, report = apply_state_preserving_sham(episodic, sham_pair_id=hist["fixture_id"])
        sh_sc = _ev(sham_ep, hist, pack)
        er_sc = _ev(_erase_slot(episodic, 0), hist, pack)
        fnm_sc = _ev(episodic, hist, pack, force_no_memory=True)
        donor_val = final_packs[final_donor[str(hist["fixture_id"])]]["value"]
        do_sc = _ev(episodic, hist, pack, value_override=donor_val)
        rand_val = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=str(hist["fixture_id"]))
        rd_sc = _ev(episodic, hist, pack, value_override=rand_val)
        delta = float(e_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        sham_e = abs(float(sh_sc["mean_logprob"]) - float(e_sc["mean_logprob"]))
        er_ld = _logit_delta(er_sc["logits"], n_sc["logits"])
        fnm_ld = _logit_delta(fnm_sc["logits"], n_sc["logits"])
        selected = er_sc["selected_slot"]
        erase_away = bool(er_sc["null"] or (selected is not None and int(selected) != 0))
        erase_ok = causal_erasure_ok(
            erase_routes_away=erase_away,
            residual_erase=float(er_sc["mean_logprob"]) - float(n_sc["mean_logprob"]),
            max_abs_logit_delta=er_ld["max_abs_logit_delta"],
            argmax_agreement=er_ld["argmax_agreement"],
            identical_path=bool(er_sc["null"]),
        )
        fnm_ok = no_memory_equivalent(
            max_abs_logit_delta=fnm_ld["max_abs_logit_delta"],
            argmax_agreement=fnm_ld["argmax_agreement"],
            identical_path=True,
        )
        seed_g = _crn_seed(str(hist["fixture_id"]) + "|final")
        gen_e = serving_generate(decoder, tokenizer, e_sc["embeds"], seed=seed_g)
        gen_n = serving_generate(decoder, tokenizer, n_sc["embeds"], seed=seed_g)
        free_d = float(aligned_fidelity(gen_e, str(hist["asst_text"]))) - float(
            aligned_fidelity(gen_n, str(hist["asst_text"]))
        )
        final_rows.append(
            {
                "ran": True,
                "id": hist["id"],
                "stratum": hist["stratum"],
                "fixture_id": hist["fixture_id"],
                "routing_ok": int(e_sc["selected_slot"] == 0),
                "delta_tf": delta,
                "free_delta": free_d,
                "erase_ok": int(erase_ok),
                "fnm_ok": int(fnm_ok),
                "sham_handling": sham_e,
                "sham_preserves": int(
                    sham_e <= epsilon_semantic and report["preserves_canonical_e"]
                ),
                "donor_delta": float(do_sc["mean_logprob"]) - float(n_sc["mean_logprob"]),
                "random_delta": float(rd_sc["mean_logprob"]) - float(n_sc["mean_logprob"]),
            }
        )
    f_deltas = [float(r["delta_tf"]) for r in final_rows]
    f_frees = [float(r["free_delta"]) for r in final_rows]
    f_routing = float(sum(int(r["routing_ok"]) for r in final_rows) / len(final_rows))
    f_util = utility_gate(
        routing_rate=f_routing,
        mean_delta_tf=float(sum(f_deltas) / len(f_deltas)),
        positive_frac=float(sum(1 for d in f_deltas if d > 0) / len(f_deltas)),
        mean_free_delta=float(sum(f_frees) / len(f_frees)),
        routing_min=FINAL_ROUTING_MIN,
    )
    f_strat = stratum_generality(final_rows)
    f_ci = bootstrap_mean_ci(
        f_deltas, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "final")
    )
    f_ident = ci_excludes_negligible(f_ci, epsilon_semantic=epsilon_semantic)
    f_erase = all(int(r["erase_ok"]) == 1 for r in final_rows)
    f_fnm = all(int(r["fnm_ok"]) == 1 for r in final_rows)
    f_sham = all(int(r["sham_preserves"]) == 1 for r in final_rows)
    flags["final_utility_ok"] = bool(f_util["utility_ok"])
    flags["final_generality_ok"] = bool(f_strat["stratum_generality_ok"])
    flags["final_identifiability_ok"] = bool(f_ident)
    flags["final_causal_ok"] = bool(f_erase and f_fnm and f_sham)
    _write_csv(o / "semantic_final.csv", final_rows)
    write_json(o / "semantic_final_summary.json", {**summarize_deltas(f_deltas), **f_ci})
    write_json(o / "semantic_final_strata.json", f_strat)
    write_json(
        o / "semantic_final_controls.json",
        {"erase_ok": f_erase, "fnm_ok": f_fnm, "sham_preserves": f_sham},
    )
    write_json(
        o / "semantic_final_gates.json",
        {
            "utility": f_util,
            "stratum": f_strat,
            "identifiability_ok": f_ident,
            "causal_ok": flags["final_causal_ok"],
            "epsilon_semantic": epsilon_semantic,
        },
    )
    log(
        f"TASK 8 final util={flags['final_utility_ok']} gen={flags['final_generality_ok']} "
        f"ident={f_ident} causal={flags['final_causal_ok']}"
    )
    if not (
        flags["final_utility_ok"]
        and flags["final_generality_ok"]
        and flags["final_identifiability_ok"]
        and flags["final_causal_ok"]
    ):
        log("STOP: FINAL failed")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 9: multi-slot (prospectively assigned, not selected by effect size)")
    if not (multi_meta["ok"] and unmatched_meta["ok"]):
        flags["semantic_multi_routing_ok"] = False
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    multi_constructed: dict[str, dict[str, Any]] = {}
    for hist in multi_hists + unmatched_hists:
        key, value = _opt_value(hist, context="ri04_d04_r03_multi_direct_eopt")
        multi_constructed[str(hist["fixture_id"])] = {"hist": hist, "key": key, "value": value}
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
    single_mean = float(sum(f_deltas) / len(f_deltas))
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
            multi_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "load": bank["load"],
                    "fixture_id": mem["fixture_id"],
                    "slot": i,
                    "routing_ok": int(ok),
                    "delta_tf": delta_tf,
                    "null": int(bool(scored["null"])),
                }
            )
        null_hits = 0
        for um in unmatched_hists:
            pack = multi_constructed[um["fixture_id"]]
            usc = _ev(episodic, um, pack)
            null_ok = bool(usc["null"])
            null_hits += int(null_ok)
            multi_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "load": bank["load"],
                    "fixture_id": um["fixture_id"],
                    "unmatched": 1,
                    "routing_ok": int(null_ok),
                    "null": int(null_ok),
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
        if bank["bank_id"] in {"load4-0", "load8-0"}:
            before = clone_episodic(episodic)
            swapped_v = _swap_dim(episodic, 0, 1, which="value")
            q0 = multi_constructed[members[0]["fixture_id"]]
            a = _ev(swapped_v, members[0], q0)
            value_route_ok = a["selected_slot"] == 0
            swapped_k = _swap_dim(episodic, 0, 1, which="key")
            bsc = _ev(swapped_k, members[0], q0)
            key_follows = bsc["selected_slot"] == 1
            mapping = {0: 1, 1: 0}
            for s in range(G01_8B_N_SLOTS):
                if s not in mapping:
                    mapping[s] = s
            permuted = remap_occupied(episodic, mapping)
            psc = _ev(permuted, members[0], q0)
            perm_invariant = psc["selected_slot"] == 1
            erased = _erase_slot(episodic, 0)
            untouched = True
            for j in range(G01_8B_N_SLOTS):
                if j == 0:
                    continue
                if not torch.equal(before.keys[j], erased.keys[j]) or not torch.equal(
                    before.values[j], erased.values[j]
                ):
                    untouched = False
            esc = _ev(erased, members[0], q0)
            erase_gone = bool(esc["null"] or esc["selected_slot"] != 0)
            other = _ev(erased, members[1], multi_constructed[members[1]["fixture_id"]])
            other_stable = other["selected_slot"] == 1
            um0 = unmatched_hists[0]
            unmatched_null = bool(_ev(episodic, um0, multi_constructed[um0["fixture_id"]])["null"])
            bank_surgery = (
                value_route_ok
                and key_follows
                and perm_invariant
                and erase_gone
                and untouched
                and other_stable
                and unmatched_null
            )
            if not bank_surgery:
                surgery_ok = False
            surgery_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "value_only_route_ok": int(value_route_ok),
                    "key_only_follows_key": int(key_follows),
                    "whole_slot_perm_ok": int(perm_invariant),
                    "selective_erase_gone": int(erase_gone),
                    "untouched_slots_bitwise": int(untouched),
                    "other_slot_stable": int(other_stable),
                    "unmatched_null": int(unmatched_null),
                    "ok": int(bank_surgery),
                }
            )
            if bank["bank_id"] == "load4-0":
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
                    "pre_delta_tf": float(dtf[0]),
                }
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
                    context="ri04_d04_r03_revision_eopt",
                )
                revised = clone_episodic(episodic)
                revised.values[0] = rev_val
                untouched_rev = True
                for j in range(G01_8B_N_SLOTS):
                    if j == 0:
                        continue
                    if not torch.equal(episodic.keys[j], revised.keys[j]) or not torch.equal(
                        episodic.values[j], revised.values[j]
                    ):
                        untouched_rev = False
                rsc = _ev(revised, mem0, q0, target_ids=amended_target)
                n_am = _ev(revised, mem0, q0, target_ids=amended_target, force_no_memory=True)
                reflects = (float(rsc["mean_logprob"]) - float(n_am["mean_logprob"])) > 0.0
                other1_ok = (
                    _ev(revised, members[1], multi_constructed[members[1]["fixture_id"]])[
                        "selected_slot"
                    ]
                    == 1
                )
                rev_ok = bool(reflects and untouched_rev and other1_ok)
                if not rev_ok:
                    surgery_ok = False
                revision_payload = {
                    "ran": True,
                    "ok": rev_ok,
                    "reflects_revised_content": reflects,
                    "untouched_slots_bitwise": untouched_rev,
                    "not_amortized_writer": True,
                    "does_not_earn_learned_cpsi": True,
                }

    _write_csv(o / "semantic_multi_slot.csv", multi_rows if multi_rows else [skip_row("empty")])
    _write_csv(
        o / "semantic_slot_surgery.csv", surgery_rows if surgery_rows else [skip_row("no_surgery")]
    )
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
        },
    )
    if not (multi_routing_ok and multi_functional_ok and flags["semantic_multi_surgery_ok"]):
        log("STOP: semantic multi-slot failed")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 10: complete-carrier fresh-process restore")
    restore_ok = False
    restore_payload: dict[str, Any] = skip_row("not_reached")
    preboundary: dict[str, Any] = skip_row("not_reached")
    logical = None
    measured_total = None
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
        measured_total = int(ser_json) + int(ser_st)
        before_e = e_hash(restore_state)
        before_s = s_hash(restore_state)
        before_h = hash_state(restore_state)
        preboundary = {
            "e_hash": before_e,
            "s_hash": before_s,
            "state_hash": before_h,
            "compiler_sha256": compiler_sha,
            "tau": tau,
            "serialized_total_bytes": measured_total,
            "logical_es_bytes": compact_es_bytes(restore_state),
            "serialized_only_es": True,
        }
        write_json(o / "restore_preboundary.json", preboundary)
        worker_out = o / "worker" / "restore"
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
                    "g01-d01f4-ri04-d04-r03-restore-worker",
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
            )
            restore_payload = {"ran": True, "passed": restore_ok, "worker": worker}
        except Exception as exc:
            restore_ok = False
            restore_payload = {"ran": True, "passed": False, "error": str(exc)}
    flags["restore_ok"] = restore_ok
    write_json(o / "restore_replay.json", restore_payload)
    if not (o / "restore_preboundary.json").is_file():
        write_json(o / "restore_preboundary.json", preboundary)
    if not restore_ok:
        log("STOP: SEMANTIC_READER_POM_BOUNDARY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 11: state census")
    census_state_obj = restore_state or empty_adopted_8b_state(work_package=WORK_PACKAGE)
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    chassis.state = census_state_obj
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    hidden_undeclared = chassis.hidden_carrier_scan()
    hidden_ok = hidden_undeclared == []
    census = census_state(chassis.state)
    logical = compact_es_bytes(chassis.state)
    census_ok = bool(
        logical <= POM_INHERITED_STATE_CEILING_BYTES
        and logical <= HARD_CEILING_BYTES
        and (measured_total or 0) <= POM_INHERITED_STATE_CEILING_BYTES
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
            "direct_eopt_optimizer_cross_pom": False,
            "canonical_only": ["E", "S"],
            "passed": True,
        },
    )
    return _finalize(
        o=o,
        identity=identity,
        r02_snap=r02_snap,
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
    r02_snap: Any,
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
    _ = (decoder, pca, alt_b, cfg)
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
        sham_diagnosis=flags.get("sham_diagnosis"),
        sham_definition_ok=flags.get("sham_definition_ok"),
        sham_handling_stable=flags.get("sham_handling_stable"),
        oracle_ok=flags.get("oracle_ok"),
        compact_ok=flags.get("compact_ok"),
        donor_direction_ok=flags.get("donor_direction_ok"),
        final_utility_ok=flags.get("final_utility_ok"),
        final_generality_ok=flags.get("final_generality_ok"),
        final_identifiability_ok=flags.get("final_identifiability_ok"),
        final_causal_ok=flags.get("final_causal_ok"),
        semantic_multi_routing_ok=flags.get("semantic_multi_routing_ok"),
        semantic_multi_functional_ok=flags.get("semantic_multi_functional_ok"),
        semantic_multi_surgery_ok=flags.get("semantic_multi_surgery_ok"),
        restore_ok=flags.get("restore_ok"),
        census_ok=flags.get("census_ok"),
        hidden_carrier_ok=flags.get("hidden_carrier_ok"),
    )
    next_stage = next_stage_for(primary)
    extra_next: dict[str, Any] = {}
    if primary == CLASS_A:
        extra_next = writer_readiness_design_only()
    elif primary == CLASS_G:
        extra_next = {"compiler_readiness": compiler_readiness_design_only()}
    write_json(o / "next_stage_readiness.json", {**next_stage, **extra_next})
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
            "r02_primary_preserved": R02_PRIMARY_PRESERVED,
            "r01_primary_preserved": R01_PRIMARY,
            "d04_primary_preserved": "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
            "adopts_active_candidate_reader": primary == CLASS_A,
            "does_not_rewrite_d04": True,
            "does_not_rewrite_r01": True,
            "does_not_rewrite_r02": True,
            "logical_state_bytes": logical_bytes,
            "serialized_state_bytes": serialized_bytes,
        },
    )
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes()
    accel_hours = wall / 3600.0
    write_json(
        o / "resource_snapshot.json",
        {
            "wall_time_s": wall,
            "accelerator_hours": accel_hours,
            "peak_vram_bytes": peak,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "charged_usd": 0.0,
            "charged_status": CHARGED_STATUS_PENDING,
            "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
            "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
            "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
            "billing_source": BILLING_SOURCE,
            "billing_note": BILLING_NOTE,
            "not_exact_runpod_billed_total": True,
            "do_not_invent_usd_from_gpu_hours": True,
            "gpt_judge_calls": 0,
            "failed_run_hours": 0.0,
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "tau": tau,
        "compiler_sha256": compiler_sha,
        "epsilon_semantic": epsilon_semantic,
        "r02_evidence_commit": R02_EVIDENCE_COMMIT,
        "r02_report_commit": R02_REPORT_COMMIT,
        "decision_record_id": DECISION_RECORD_ID,
        "reader_name": READER_NAME,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "logical_state_bytes": logical_bytes,
        "serialized_state_bytes": serialized_bytes,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(r02_snap, R02_REQUIRED_ARTIFACTS, r02_dir())
    verify_sealed(d04_snap, D04_REQUIRED_ARTIFACTS, d04_dir())
    _ = D04_DIR_NAME
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description="G01-D01F4-RI04-D04-R03 sham-control semantics and compiler generality",
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    log(f"PRIMARY {primary}")
    if torch.cuda.is_available():
        _free_cuda()
    return summary
