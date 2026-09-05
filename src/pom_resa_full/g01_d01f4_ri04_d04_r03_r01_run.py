"""Executable body of G01-D01F4-RI04-D04-R03-R01."""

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
    CALIBRATION_IDS as R03_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    DEVELOPMENT_IDS as R03_DEVELOPMENT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    FINAL_IDS as R03_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    MULTI_SLOT_IDS as R03_MULTI_SLOT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    UNMATCHED_IDS as R03_UNMATCHED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    CATASTROPHIC_DROP_FRAC,
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    DEV_COMPILER_N_ANSWERS,
    DIAGNOSTIC_STRATA,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FINAL_IDS,
    FINAL_ROUTING_MIN,
    FIXTURES_PERMIT_LOAD16,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    LOADS,
    MULTI_SLOT_BY_STRATUM,
    MULTI_SLOT_ROUTING_MIN,
    N_BANKS_LOAD4,
    N_BANKS_LOAD8,
    N_BANKS_LOAD16,
    N_DONOR_DIRECTION_PAIRS,
    N_FINAL,
    OPEN_SET_NULL_MIN,
    POM_INHERITED_STATE_CEILING_BYTES,
    RANDOM_E_SEED_OFFSET,
    REVISION_PREFIX,
    SEMANTIC_CRN_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    UNMATCHED_BY_STRATUM,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    freeze_generator_registration,
    fresh_donor_direction_pairs,
    pair_identity_material,
    r02_r03_donor_direction_pairs,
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
from pom_resa_full.g01_d01f4_ri04_d04_r01_run import (
    _direct_eopt_value,
    _erase_slot,
    _eval_read,
    _history_from_item,
    _identity_record,
    _load_ranked_stratum,
    _logit_delta,
    _mark_current,
    _single_slot_state,
    _swap_dim,
    _tokenize_hist,
    load_named_histories,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    D04_DIR_NAME,
    D04_REQUIRED_ARTIFACTS,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    R01_EVIDENCE_COMMIT,
    R01_PRIMARY,
    R02_EVIDENCE_COMMIT,
    R02_FROZEN_HASH_KEYS,
    R02_PRIMARY_PRESERVED,
    R02_REPORT_COMMIT,
    R03_EVIDENCE_COMMIT,
    R03_PRIMARY_PRESERVED,
    R03_REPORT_COMMIT,
    R03_REQUIRED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    apply_state_preserving_sham,
    assert_compiler_sha256,
    assert_firewalls,
    assert_frozen_tau,
    assert_r03_r01_provenance,
    bootstrap_mean_ci,
    causal_erasure_ok,
    ci_excludes_negligible,
    classify_primary,
    clone_episodic,
    convert_r03_row_to_common_axis,
    d04_dir,
    directeopt_source_sha256,
    directional_gate,
    directional_pair_ok,
    freeze_directeopt_audit_contract,
    freeze_directional_metric_registration,
    freeze_prospective_gates,
    identities_hash,
    interpretation_corrections,
    load_r03_donor_direction_csv,
    next_stage_for,
    no_memory_equivalent,
    oracle_source_sha256,
    out_dir,
    prompt_prior_diagnosis,
    r03_dir,
    r03_provenance_repair_record,
    reject_undeclared_restore_fields,
    ri04_d03_dir,
    skip_row,
    stratum_generality,
    summarize_deltas,
    utility_gate,
    writer_readiness_note,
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
        "fresh_directional_results.csv",
        "semantic_final.csv",
        "semantic_multi_slot.csv",
        "semantic_slot_surgery.csv",
    )
    json_names = (
        "r03_provenance_repair.json",
        "r03_directional_metric_audit.json",
        "directional_metric_registration.json",
        "r03_retrospective_directional_rescore.json",
        "fresh_directional_fixture_manifest.json",
        "fresh_directional_gates.json",
        "donor_transplant_directionality.json",
        "final_semantic_partition_hashes.json",
        "semantic_final_gates.json",
        "semantic_final_strata.json",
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


def _load_stratum_id_map(
    source: dict[str, Any],
    tokenizer: Any,
    *,
    by_stratum: dict[str, tuple[str, ...]],
    family: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {s: [] for s in DIAGNOSTIC_STRATA}
    for stratum in DIAGNOSTIC_STRATA:
        ranked = _load_ranked_stratum(source, stratum)
        by_id = {str(item.get("id")): item for item in ranked if isinstance(item, dict)}
        for item_id in by_stratum.get(stratum, ()):
            item = by_id.get(item_id)
            if item is None:
                missing[stratum].append(item_id)
                continue
            try:
                hist = _history_from_item(item, stratum=stratum, tokenizer=tokenizer, family=family)
            except InvalidConfigError:
                missing[stratum].append(item_id)
                continue
            if hist is None:
                missing[stratum].append(item_id)
                continue
            rows.append(hist)
    rows.sort(key=lambda r: (str(r["stratum"]), str(r["id"])))
    expected = sum(len(v) for v in by_stratum.values())
    ok = all(not missing[s] for s in DIAGNOSTIC_STRATA) and len(rows) == expected
    return rows, {"ok": ok, "missing": missing, "n": len(rows), "family": family}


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


def run_g01_d01f4_ri04_d04_r03_r01(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_r03_r01_provenance()
    assert_firewalls()
    r03_snap = snapshot_dir_artifacts(
        r03_dir(),
        R03_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=R03_PRIMARY_PRESERVED,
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
            "024_not_free": True,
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
    r03_prov = json.loads((r03_dir() / "provenance.json").read_text(encoding="utf-8"))
    r03_src = r03_prov.get("source_and_checkpoint_sha256") or {}
    frozen_ok = True
    mismatches: list[str] = []
    for hash_name in R02_FROZEN_HASH_KEYS:
        observed = str(src_hashes[hash_name])
        expected = str(r03_src.get(hash_name))
        if observed != expected:
            frozen_ok = False
            mismatches.append(hash_name)
    tau_reg = json.loads(
        (d04_dir() / "null_threshold_registration.json").read_text(encoding="utf-8")
    )
    assert_frozen_tau(float(tau_reg["tau"]))
    tau = float(FROZEN_TAU)
    if float(r03_prov.get("frozen_tau")) != float(tau):
        frozen_ok = False
        mismatches.append("frozen_tau")
    if float(r03_prov.get("frozen_tau", tau)) != float(FROZEN_TAU):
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
            "r03_architecture_hashes": {k: r03_src.get(k) for k in R02_FROZEN_HASH_KEYS},
            "architecture_mismatches": mismatches,
            "directeopt_inherited_from_r01": True,
            "oracle_inherited_from_ri04": True,
            "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        },
    )
    repair = r03_provenance_repair_record()
    write_json(o / "r03_provenance_repair.json", repair)
    log(
        "TASK 0: R03 provenance repair "
        f"evidence={repair['r03_evidence_commit']} report={repair['r03_report_commit']}"
    )

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "r03_evidence_commit": R03_EVIDENCE_COMMIT,
            "r03_report_commit": R03_REPORT_COMMIT,
            "r03_primary_preserved": R03_PRIMARY_PRESERVED,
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
            "does_not_rewrite_r03": True,
            "does_not_increase_m": True,
            "r03_panel_cannot_qualify": True,
            "generator": generator_registration,
            "interpretation_corrections": corrections,
            "prospective_gates": prospective,
            **identity,
        },
    )

    flags: dict[str, Any] = {
        "r03_provenance_ok": bool(identity.get("r03_provenance_ok")),
        "frozen_reader_ok": frozen_ok,
        "leakage_or_contamination": False,
        "prompt_prior_diagnosis_ok": None,
        "directional_ok": None,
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
    registered: dict[str, Any] = {"epsilon_semantic": float(FROZEN_EPSILON_SEMANTIC)}

    def _stop(**extra: Any) -> dict[str, Any]:
        extra.setdefault("epsilon_semantic", registered["epsilon_semantic"])
        return _finalize(
            o=o,
            identity=identity,
            r03_snap=r03_snap,
            d04_snap=d04_snap,
            t0=t0,
            persist_ledger=persist_ledger,
            log=log,
            flags=flags,
            compiler_sha=compiler_sha,
            tau=tau,
            **extra,
        )

    if not flags["r03_provenance_ok"]:
        log("STOP: R03_EVIDENCE_PROVENANCE_INVALID")
        return _stop()
    if not frozen_ok:
        log("STOP: FROZEN_READER_PROVENANCE_MISMATCH")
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
    final_hists, final_meta = load_named_histories(
        source, tokenizer, ids=FINAL_IDS, family="semantic_r03_r01_final"
    )
    multi_hists, multi_meta = _load_stratum_id_map(
        source,
        tokenizer,
        by_stratum=MULTI_SLOT_BY_STRATUM,
        family="semantic_r03_r01_multi_slot",
    )
    unmatched_hists, unmatched_meta = _load_stratum_id_map(
        source,
        tokenizer,
        by_stratum=UNMATCHED_BY_STRATUM,
        family="semantic_r03_r01_unmatched",
    )
    exposed = (
        {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in D04_EXPOSED_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R01_FINAL_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R01_CANARY_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_CALIBRATION_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_FINAL_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_MULTI_SLOT_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R02_UNMATCHED_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R03_CALIBRATION_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R03_DEVELOPMENT_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R03_FINAL_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R03_MULTI_SLOT_IDS}
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R03_UNMATCHED_IDS}
    )
    for hist in final_hists + multi_hists + unmatched_hists:
        _prepare_hist(tokenizer, hist)
    final_ids = {str(h["fixture_id"]) for h in final_hists}
    multi_ids = {str(h["fixture_id"]) for h in multi_hists}
    unmatched_ids = {str(h["fixture_id"]) for h in unmatched_hists}
    overlap = bool(
        (final_ids & exposed)
        or (multi_ids & exposed)
        or (unmatched_ids & exposed)
        or (final_ids & multi_ids)
        or (final_ids & unmatched_ids)
        or (multi_ids & unmatched_ids)
    )
    leakage = any(
        h["used_final_trigger"] or not h["prompt_ids"] or not h["target_ids"]
        for h in final_hists + multi_hists
    )
    flags["leakage_or_contamination"] = bool(leakage or overlap)
    final_identity_recs = [
        _identity_record(h, h["prompt_ids"], h["target_ids"]) for h in final_hists
    ]
    write_json(
        o / "final_semantic_partition_hashes.json",
        {
            "final_identities_sha256": identities_hash(final_identity_recs),
            "hashed_before_directeopt": True,
            "n": len(final_identity_recs),
            "final_ids": sorted(final_ids),
            "id_range": "0129-0144",
            "records": final_identity_recs,
            "meta": final_meta,
        },
    )
    fresh_pairs = list(fresh_donor_direction_pairs())
    if len(fresh_pairs) != N_DONOR_DIRECTION_PAIRS:
        flags["leakage_or_contamination"] = True
    write_json(
        o / "fresh_directional_fixture_manifest.json",
        {
            "n_pairs": len(fresh_pairs),
            "hashed_before_directeopt": True,
            "identities_sha256": identities_hash([pair_identity_material(p) for p in fresh_pairs]),
            "disjoint_from_r02_r03": True,
            "r03_panel_cannot_qualify": True,
            "pairs": [pair_identity_material(p) for p in fresh_pairs],
        },
    )
    if flags["leakage_or_contamination"] or not final_meta["ok"] or len(final_hists) != N_FINAL:
        log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    eopt_contract = freeze_directeopt_audit_contract()
    _ = eopt_contract
    _ = FIXTURES_PERMIT_LOAD16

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

    log("TASK 1-4: register baseline-subtracted directional metric")
    epsilon_semantic = float(FROZEN_EPSILON_SEMANTIC)
    registered["epsilon_semantic"] = epsilon_semantic
    metric_reg = freeze_directional_metric_registration(epsilon_semantic=epsilon_semantic)
    write_json(o / "directional_metric_registration.json", metric_reg)

    def _pair_bundle(pair: dict[str, str]) -> dict[str, Any]:
        ids_a = list(encode_text(tokenizer, pair["target_a"]))[:TF_PREFIX_TOKENS]
        ids_b = list(encode_text(tokenizer, pair["target_b"]))[:TF_PREFIX_TOKENS]
        q_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, pair["query"])))
        hist_a = {
            "fixture_id": pair["pair_id"] + ":A",
            "user_text": pair["query"],
            "asst_text": pair["target_a"],
            "prompt_ids": q_ids,
            "target_ids": ids_a,
        }
        hist_b = {
            "fixture_id": pair["pair_id"] + ":B",
            "user_text": pair["query"],
            "asst_text": pair["target_b"],
            "prompt_ids": q_ids,
            "target_ids": ids_b,
        }
        qhist = {
            "fixture_id": pair["pair_id"] + ":Q",
            "user_text": pair["query"],
            "asst_text": pair["target_a"],
            "prompt_ids": q_ids,
            "target_ids": ids_a,
        }
        return {
            "hist_a": hist_a,
            "hist_b": hist_b,
            "qhist": qhist,
            "ids_a": ids_a,
            "ids_b": ids_b,
        }

    def _contrast(
        episodic: Any,
        pack: dict[str, Any],
        qhist: dict[str, Any],
        ids_a: list[int],
        ids_b: list[int],
        **kw: Any,
    ) -> float:
        sa = float(_ev(episodic, qhist, pack, target_ids=ids_a, **kw)["mean_logprob"])
        sb = float(_ev(episodic, qhist, pack, target_ids=ids_b, **kw)["mean_logprob"])
        return sa - sb

    log("TASK 0b: R03 directional audit and C_N prompt-prior diagnosis")
    r03_csv = load_r03_donor_direction_csv()
    r03_pairs = list(r02_r03_donor_direction_pairs())
    r03_by_id = {p["pair_id"]: p for p in r03_pairs}
    audit_rows: list[dict[str, Any]] = []
    for rec in r03_csv:
        pair = r03_by_id[str(rec["pair_id"])]
        bun = _pair_bundle(pair)
        dummy_key = writer.encode_key(
            decoder, torch.tensor([bun["qhist"]["prompt_ids"]], dtype=torch.long, device=device)
        ).float()
        dummy_val = torch.zeros(CANONICAL_E_DIM)
        dummy_e = _single_slot_state(dummy_key.detach().cpu(), dummy_val)
        dummy_pack = {"key": dummy_key.detach().cpu(), "value": dummy_val}
        c_n = _contrast(
            dummy_e, dummy_pack, bun["qhist"], bun["ids_a"], bun["ids_b"], force_no_memory=True
        )
        converted = convert_r03_row_to_common_axis(rec, c_n=c_n)
        converted.update(
            {
                "target_a": pair["target_a"],
                "target_b": pair["target_b"],
                "c_ea": converted["c_a"],
                "c_eb": converted["c_b"],
                "c_erase_a": converted["c_erase_a"],
                "c_fnm_a": converted["c_fnm_a"],
            }
        )
        audit_rows.append(converted)
        log(f"  audit {pair['pair_id']} C_N={c_n:.4f} C_ERASE={converted['c_erase_a']:.4f}")
    diagnosis = prompt_prior_diagnosis(audit_rows, epsilon_semantic=epsilon_semantic)
    write_json(
        o / "r03_directional_metric_audit.json",
        {
            "rows": audit_rows,
            "diagnosis": diagnosis,
            "r03_scientific_outputs_unmodified": True,
            "common_signed_axis": True,
        },
    )
    flags["prompt_prior_diagnosis_ok"] = bool(diagnosis["reproduced"])
    log(f"TASK 0 diagnosis reproduced={diagnosis['reproduced']}")
    if not flags["prompt_prior_diagnosis_ok"]:
        log("STOP: R03_PROMPT_PRIOR_DIAGNOSIS_NOT_REPRODUCED")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 5 retrospective: rescore R03 panel under new metric (cannot qualify)")
    retro_rows: list[dict[str, Any]] = []
    for converted in audit_rows:
        m_a = float(converted["m_a"])
        m_b = float(converted["m_b"])
        d_atob = float(converted["d_atob"])
        retro_rows.append(
            {
                "ran": True,
                "pair_id": converted["pair_id"],
                "family": converted["family"],
                "c_n": converted["c_n"],
                "c_a": converted["c_a"],
                "c_b": converted["c_b"],
                "m_a": m_a,
                "m_b": m_b,
                "d_atob": d_atob,
                "movement_ok": m_a > epsilon_semantic and m_b > epsilon_semantic,
                "cannot_qualify_r03_r01": True,
            }
        )
    n_retro_move = sum(1 for r in retro_rows if r["movement_ok"])
    write_json(
        o / "r03_retrospective_directional_rescore.json",
        {
            "n": len(retro_rows),
            "n_movement_ok": n_retro_move,
            "movement_frac": (n_retro_move / len(retro_rows)) if retro_rows else 0.0,
            "r03_panel_cannot_qualify": True,
            "qualifies_r03_r01": False,
            "rows": retro_rows,
        },
    )

    log("TASK 5: fresh directional panel")
    fresh_rows: list[dict[str, Any]] = []
    for pair in fresh_pairs:
        bun = _pair_bundle(pair)
        key_a, val_a = _opt_value(bun["hist_a"], context="ri04_d04_r03_r01_dd_a")
        key_b, val_b = _opt_value(bun["hist_b"], context="ri04_d04_r03_r01_dd_b")
        e_a = _single_slot_state(key_a, val_a)
        e_b = _single_slot_state(key_b, val_b)
        pack_a = {"key": key_a, "value": val_a}
        pack_b = {"key": key_b, "value": val_b}
        c_n = _contrast(e_a, pack_a, bun["qhist"], bun["ids_a"], bun["ids_b"], force_no_memory=True)
        c_a = _contrast(e_a, pack_a, bun["qhist"], bun["ids_a"], bun["ids_b"])
        c_b = _contrast(e_b, pack_b, bun["qhist"], bun["ids_a"], bun["ids_b"])
        c_a_from_b = _contrast(
            e_a, pack_a, bun["qhist"], bun["ids_a"], bun["ids_b"], value_override=val_b
        )
        c_b_from_a = _contrast(
            e_b, pack_b, bun["qhist"], bun["ids_a"], bun["ids_b"], value_override=val_a
        )
        erased_a = _erase_slot(e_a, 0)
        erased_b = _erase_slot(e_b, 0)
        c_erase_a = _contrast(erased_a, pack_a, bun["qhist"], bun["ids_a"], bun["ids_b"])
        c_erase_b = _contrast(erased_b, pack_b, bun["qhist"], bun["ids_a"], bun["ids_b"])
        c_fnm_a = _contrast(
            e_a, pack_a, bun["qhist"], bun["ids_a"], bun["ids_b"], force_no_memory=True
        )
        c_fnm_b = _contrast(
            e_b, pack_b, bun["qhist"], bun["ids_a"], bun["ids_b"], force_no_memory=True
        )
        sham_a, _rep_a = apply_state_preserving_sham(
            e_a, sham_pair_id=str(bun["hist_a"]["fixture_id"])
        )
        sham_b, _rep_b = apply_state_preserving_sham(
            e_b, sham_pair_id=str(bun["hist_b"]["fixture_id"])
        )
        c_sham_a = _contrast(sham_a, pack_a, bun["qhist"], bun["ids_a"], bun["ids_b"])
        c_sham_b = _contrast(sham_b, pack_b, bun["qhist"], bun["ids_a"], bun["ids_b"])
        rand_a = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=str(bun["hist_a"]["fixture_id"]))
        rand_b = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=str(bun["hist_b"]["fixture_id"]))
        c_rand_a = _contrast(
            e_a, pack_a, bun["qhist"], bun["ids_a"], bun["ids_b"], value_override=rand_a
        )
        c_rand_b = _contrast(
            e_b, pack_b, bun["qhist"], bun["ids_a"], bun["ids_b"], value_override=rand_b
        )
        scored = directional_pair_ok(
            c_n=c_n,
            c_a=c_a,
            c_b=c_b,
            c_a_from_b=c_a_from_b,
            c_b_from_a=c_b_from_a,
            c_erase_a=c_erase_a,
            c_erase_b=c_erase_b,
            c_fnm_a=c_fnm_a,
            c_fnm_b=c_fnm_b,
            c_sham_a=c_sham_a,
            c_sham_b=c_sham_b,
            c_rand_a=c_rand_a,
            c_rand_b=c_rand_b,
            epsilon_semantic=epsilon_semantic,
        )
        rec = {
            "ran": True,
            "pair_id": pair["pair_id"],
            "family": pair["family"],
            "target_a": pair["target_a"],
            "target_b": pair["target_b"],
            **scored,
        }
        fresh_rows.append(rec)
        log(
            f"  fresh {pair['pair_id']} move={int(rec['movement_ok'])} "
            f"donor={int(rec['donor_ok'])} M_A={rec['m_a']:.4f} M_B={rec['m_b']:.4f}"
        )
    _write_csv(o / "fresh_directional_results.csv", fresh_rows)
    dd_gate = directional_gate(fresh_rows, epsilon_semantic=epsilon_semantic)
    ci_ma = bootstrap_mean_ci(
        [float(r["m_a"]) for r in fresh_rows],
        n_boot=BOOTSTRAP_N,
        seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "m_a"),
    )
    ci_mb = bootstrap_mean_ci(
        [float(r["m_b"]) for r in fresh_rows],
        n_boot=BOOTSTRAP_N,
        seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "m_b"),
    )
    write_json(o / "fresh_directional_gates.json", {**dd_gate, "ci_m_a": ci_ma, "ci_m_b": ci_mb})
    write_json(
        o / "donor_transplant_directionality.json",
        {
            "mean_d_atob": dd_gate["mean_d_atob"],
            "mean_d_btoa": dd_gate["mean_d_btoa"],
            "donor_frac": dd_gate["donor_frac"],
            "absolute_crossing_frac": dd_gate["absolute_crossing_frac"],
            "donor_half_effect_frac": dd_gate["donor_half_effect_frac"],
            "primary_is_directional_movement": True,
        },
    )
    flags["directional_ok"] = bool(dd_gate["ok"])
    log(f"TASK 6 directional_ok={flags['directional_ok']} frac={dd_gate['ok_frac']:.4f}")
    if not flags["directional_ok"]:
        log("STOP: SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 7: fresh FINAL compact-E qualification")
    if not (final_meta["ok"] and len(final_hists) == N_FINAL):
        flags["leakage_or_contamination"] = True
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    final_rows: list[dict[str, Any]] = []
    final_donor = _within_stratum_donors(final_hists)
    final_packs: dict[str, dict[str, Any]] = {}
    for hist in final_hists:
        key, value = _opt_value(hist, context="ri04_d04_r03_r01_final_direct_eopt")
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

    log("TASK 8: multi-slot (prospectively assigned, not selected by effect size)")
    if not (multi_meta["ok"] and unmatched_meta["ok"]):
        flags["semantic_multi_routing_ok"] = False
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    multi_constructed: dict[str, dict[str, Any]] = {}
    for hist in multi_hists + unmatched_hists:
        key, value = _opt_value(hist, context="ri04_d04_r03_r01_multi_direct_eopt")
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
                    context="ri04_d04_r03_r01_revision_eopt",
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
                    "g01-d01f4-ri04-d04-r03-r01-restore-worker",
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
        r03_snap=r03_snap,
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
    r03_snap: Any,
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
        epsilon_semantic = float(FROZEN_EPSILON_SEMANTIC)
    _write_placeholders(o, "not_reached")
    primary = classify_primary(
        r03_provenance_ok=bool(flags.get("r03_provenance_ok")),
        frozen_reader_ok=bool(flags.get("frozen_reader_ok")),
        leakage_or_contamination=bool(flags.get("leakage_or_contamination")),
        prompt_prior_diagnosis_ok=flags.get("prompt_prior_diagnosis_ok"),
        directional_ok=flags.get("directional_ok"),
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
        extra_next = {"writer_readiness": writer_readiness_note()}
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
            "r03_primary_preserved": R03_PRIMARY_PRESERVED,
            "r02_primary_preserved": R02_PRIMARY_PRESERVED,
            "r01_primary_preserved": R01_PRIMARY,
            "d04_primary_preserved": "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
            "adopts_active_candidate_reader": primary == CLASS_A,
            "active_candidate_reader": (
                "EARLY_CONTINUOUS_MEMORY_TOKENS_V1" if primary == CLASS_A else None
            ),
            "does_not_rewrite_d04": True,
            "does_not_rewrite_r01": True,
            "does_not_rewrite_r02": True,
            "does_not_rewrite_r03": True,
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
        "r03_evidence_commit": R03_EVIDENCE_COMMIT,
        "r03_report_commit": R03_REPORT_COMMIT,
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
        "does_not_rewrite_r03": True,
        "logical_state_bytes": logical_bytes,
        "serialized_state_bytes": serialized_bytes,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(r03_snap, R03_REQUIRED_ARTIFACTS, r03_dir())
    verify_sealed(d04_snap, D04_REQUIRED_ARTIFACTS, d04_dir())
    _ = D04_DIR_NAME
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-RI04-D04-R03-R01 baseline-subtracted semantic donor qualification"
                ),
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
