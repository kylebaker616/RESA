"""Executable body of G01-D01F4-RI03. Helpers live in ``g01_d01f4_ri03``."""

from __future__ import annotations

import json
import sys
import time
from typing import Any, cast

import torch

from pom_resa_full.backbone.memory_derived_kv import (
    CROSS_ATTENTION_STATUS,
    FALLBACK_LAYER,
    INSERTION_LAYERS,
    LEGACY_READER_NAME,
    PRIMARY_LAYER,
    READER_FAMILY,
    READER_NAME,
    STRUCTURED_READBACK_STATUS,
    VALUE_PATH_ADAPTER,
    VALUE_PATH_ZERO_PARAM,
    architecture_manifest,
    assert_no_ephemeral_retention,
    build_reader,
    ephemeral_tensor_manifest,
)
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b, pin_payload
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.fixtures.firewall import FixturePartition
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import (
    CANARY_NONCE_SEED_OFFSET,
    FAMILY_SEMANTIC_DEV,
    QUAL_NONCE_SEED_OFFSET,
    RI03_DEV_NAMESPACE,
    RI03_QUAL_NAMESPACE,
    VALUE_TRAIN_POOL_SEED_OFFSET,
    bindings_payload,
    build_all_bindings,
    canary_fixture_path,
    freeze_generator_registration,
    load_bindings,
    qual_fixture_path,
    ri03_seed,
    train_pool_fixture_path,
    write_fixture,
)
from pom_resa_full.g01_d01f1 import pin_memtrapbench, select_public_subset
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _write_csv,
    native_4096_present,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f2_r01 import (
    DIR_NAME as F2R01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes
from pom_resa_full.g01_d01f3_m01 import (
    EXPECTED_S_STATIC_SHA256,
    MATCH_MIN_COSINE,
    build_m01_chassis,
    config_path,
    load_frozen_s,
    s01_static_path,
)
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import (
    DECISION_RECORD_ID as DR012_ID,
)
from pom_resa_full.g01_d01f4_g00 import (
    EXPECTED_DR012_SHA256,
    M01_R01_EVIDENCE_COMMIT,
    encode_text,
    recheck_sealed,
    snapshot_sealed,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    G00_D02_REQUIRED_ARTIFACTS,
    render_chat_prompt,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    REQUIRED_ARTIFACTS as G00_D01_R01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f4_g00_d02 import CLASS_A as G00_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri01 import CLASS_B as RI01_PRIMARY
from pom_resa_full.g01_d01f4_ri01 import REQUIRED_ARTIFACTS as RI01_REQUIRED_ARTIFACTS
from pom_resa_full.g01_d01f4_ri02 import CLASS_C as RI02_PRIMARY
from pom_resa_full.g01_d01f4_ri02 import (
    DECISION_RECORD_ID as DR013_ID,
)
from pom_resa_full.g01_d01f4_ri02 import EXPECTED_DR013_SHA256
from pom_resa_full.g01_d01f4_ri02 import REQUIRED_ARTIFACTS as RI02_REQUIRED_ARTIFACTS
from pom_resa_full.g01_d01f4_ri03 import (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    DIR_NAME,
    ENTRY_EVIDENCE_COMMIT,
    ENTRY_FINDING,
    ENTRY_PRIMARY,
    EXPECTED_DR014_SHA256,
    G00_D02_EVIDENCE,
    REQUIRED_ARTIFACTS,
    RI01_EVIDENCE_COMMIT,
    RI02_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    ReaderRuntime,
    _empty_skip_csv,
    _nonce_summary_line,
    assert_firewalls,
    assert_ri03_provenance,
    baseline_equivalence,
    classify_primary,
    encode_training_pool,
    entry_dir,
    freeze_bridge_training_policy,
    freeze_direct_eopt_contract,
    freeze_teacher_forced_metric,
    g00_d02_dir,
    load_history_families,
    next_stage_for,
    out_dir,
    ri01_dir,
    ri02_dir,
    run_compact_battery,
    run_multi_slot,
    run_native_battery,
    run_pom_boundary,
    run_single_slot_stage,
    run_value_identity_matrix,
    train_kv_bridge_with_ids,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir
from pom_resa_full.state.census import census_state
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS, G01_8B_SCHEMA_VERSION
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

_ = (DIR_NAME, FALLBACK_LAYER)


def run_g01_d01f4_ri03(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    identity = assert_ri03_provenance()
    assert_firewalls()
    entry_snap = snapshot_dir_artifacts(
        entry_dir(),
        G00_D01_R01_REQUIRED_ARTIFACTS,
        primary_path="scientific_localization.json",
        expected_primary=ENTRY_PRIMARY,
    )
    ri01_snap = snapshot_dir_artifacts(
        ri01_dir(),
        RI01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI01_PRIMARY,
    )
    ri02_snap = snapshot_dir_artifacts(
        ri02_dir(),
        RI02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI02_PRIMARY,
    )
    d02_snap = snapshot_dir_artifacts(
        g00_d02_dir(),
        G00_D02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=G00_D02_PRIMARY,
    )
    prior = snapshot_sealed()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text(
        "snapshot/\nworker/\nreader_static/\ncache/\n*.safetensors\n*.pt\nrun.log\n",
        encoding="utf-8",
    )
    log_path = out / "run.log"
    log_path.write_text("", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{WORK_PACKAGE}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    source = pin_memtrapbench()
    subset = select_public_subset(source)
    if subset["n"] != 64:
        raise InvalidConfigError("public 64-example reference drifted")
    generator_registration = freeze_generator_registration()
    write_json(
        out / "decision_record_pin.json",
        {
            "decision_record_id": DECISION_RECORD_ID,
            "relpath": DECISION_RECORD_RELPATH,
            "sha256": EXPECTED_DR014_SHA256,
            "prior_decision_record_ids": [DR012_ID, DR013_ID],
            "prior_decision_record_sha256": {
                DR012_ID: EXPECTED_DR012_SHA256,
                DR013_ID: EXPECTED_DR013_SHA256,
            },
            "legacy_reader_status": LEGACY_READER_NAME,
            "cross_attention_reader_v1_status": CROSS_ATTENTION_STATUS,
            "structured_readback_v2_status": STRUCTURED_READBACK_STATUS,
            "reason": (
                "accumulated evidence localizes deterministic E addressability as working "
                "and arbitrary-value integration through external residual paths as not "
                "qualified; RESA already predeclared ephemeral memory-derived K/V"
            ),
            "supersedes_ri01_ri02_kv_fallback_condition": True,
            "does_not_rewrite_ri01_or_ri02": True,
            "new_reader_candidate": READER_NAME,
        },
    )
    write_json(
        out / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(
                [
                    "MEMORY_DERIVED_KV_SELECTIVE_SEMANTIC_PASS",
                    "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED",
                    "COMPACT_TO_NATIVE_KV_BRIDGE_NOT_QUALIFIED",
                    "MEMORY_DERIVED_KV_NONCE_GENERALIZATION_FAILURE",
                    "MEMORY_DERIVED_KV_SEMANTIC_STATE_FAILURE",
                    "MEMORY_DERIVED_KV_MULTI_SLOT_SEMANTIC_FAILURE",
                    "MEMORY_DERIVED_KV_POM_BOUNDARY_FAILURE",
                    "INVALID_HIDDEN_CARRIER_OR_LEAKAGE",
                ]
            ),
            "reader_name": READER_NAME,
            "reader_family": READER_FAMILY,
            "legacy_reader_status": LEGACY_READER_NAME,
            "cross_attention_reader_v1_status": CROSS_ATTENTION_STATUS,
            "structured_readback_v2_status": STRUCTURED_READBACK_STATUS,
            "entry_finding_required": ENTRY_FINDING,
            "entry_primary": ENTRY_PRIMARY,
            "entry_evidence_commit": ENTRY_EVIDENCE_COMMIT,
            "ri01_evidence_commit": RI01_EVIDENCE_COMMIT,
            "ri02_evidence_commit": RI02_EVIDENCE_COMMIT,
            "g00_d02_evidence_commit": G00_D02_EVIDENCE,
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_sha256": EXPECTED_DR014_SHA256,
            "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
            "backbone": pin_payload(),
            "fixture_registration": generator_registration,
            "teacher_forced_metric": freeze_teacher_forced_metric(),
            "direct_eopt_contract": freeze_direct_eopt_contract(),
            "kv_bridge_training_policy": freeze_bridge_training_policy(),
            "canonical_state": {
                "e_slots": G01_8B_N_SLOTS,
                "e_key_width": G01_8B_E_DIM,
                "e_value_width": G01_8B_E_DIM,
                "s_hidden": 32,
                "schema_version": G01_8B_SCHEMA_VERSION,
                "hard_ceiling_bytes": HARD_CEILING_BYTES,
                "expected_canonical_bytes": 131584,
                "e_logical_bytes_expected": 131456,
                "s_logical_bytes_expected": 128,
                "additional_persistent_field_added": False,
                "native_4096d_persistent_memory": False,
                "additional_trajectory_state": False,
            },
            "does_not_train_semantic_writer": True,
            "does_not_train_governance": True,
            "does_not_train_fevg": True,
            "does_not_score_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "does_not_rewrite_ri01": True,
            "does_not_rewrite_ri02": True,
            "does_not_merge": True,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            **identity,
        },
    )

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    pca_path = artifacts_dir() / F2R01_DIR_NAME / PCA_NPY
    alt_b_path = artifacts_dir() / F2R01_DIR_NAME / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    if pca.w_down_sha256() != EXPECTED_PCA_W_DOWN:
        raise InvalidConfigError("frozen PCA W_down hash drifted")
    if alt_b.w_down_sha256() != EXPECTED_ALT_B_W_DOWN:
        raise InvalidConfigError("frozen ALT-B W_down hash drifted")
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    if load_frozen_s(chassis, s01_static_path()) != EXPECTED_S_STATIC_SHA256:
        raise InvalidConfigError("frozen S01 S static hash drifted")
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("EncodeValue scale drifted")
    if abs(cfg.consolidator.match_min_cosine - MATCH_MIN_COSINE) > 0:
        raise InvalidConfigError("Cpsi threshold drifted")
    tokenizer = _qwen3_8b_tokenizer()
    thresholds = cfg.thresholds

    log("freeze development canary, value-training pool, and qualification nonce banks")
    banks = build_all_bindings(tokenizer)
    canary_bindings = cast(list[OracleBinding], banks["canary"])
    qual_bindings = cast(list[OracleBinding], banks["qual"])
    train_cues = cast(list[int], banks["train_cues"])
    train_answers = cast(list[int], banks["train_answers"])
    write_fixture(
        bindings_payload(
            canary_bindings,
            partition=FixturePartition.DEV,
            namespace=RI03_DEV_NAMESPACE,
            seed_offset=CANARY_NONCE_SEED_OFFSET,
            seed=ri03_seed(CANARY_NONCE_SEED_OFFSET, qualification=False),
            role="native_kv_canary",
        ),
        canary_fixture_path(),
        role="dev",
    )
    write_fixture(
        bindings_payload(
            qual_bindings,
            partition=FixturePartition.DEV,
            namespace=RI03_QUAL_NAMESPACE,
            seed_offset=QUAL_NONCE_SEED_OFFSET,
            seed=ri03_seed(QUAL_NONCE_SEED_OFFSET, qualification=True),
            role="nonce_qualification",
        ),
        qual_fixture_path(),
        role="dev",
    )
    write_json(
        train_pool_fixture_path(),
        {
            "partition": FixturePartition.DEV.value,
            "work_package": WORK_PACKAGE,
            "cues": train_cues,
            "answers": train_answers,
            "n_cues": len(train_cues),
            "n_answers": len(train_answers),
            "seed_offset": VALUE_TRAIN_POOL_SEED_OFFSET,
        },
    )
    canary_bindings = load_bindings(canary_fixture_path(), role="dev")
    qual_bindings = load_bindings(qual_fixture_path(), role="dev")
    families = load_history_families(source, subset, tokenizer)
    log(
        f"        eligible={banks['n_eligible']} "
        f"canary/qual disjoint={banks['overlap']['canary_qual_disjoint']} "
        f"train_cues={len(train_cues)} train_answers={len(train_answers)}"
    )

    readers = {
        layer: build_reader(
            layer_index=layer,
            hidden_dim=QWEN3_8B_HIDDEN,
            e_dim=CANONICAL_E_DIM,
            n_slots=G01_8B_N_SLOTS,
            device=decoder.device,
            use_adapter=False,
            pca_up=pca.w_up.detach(),
            alt_b_up=alt_b.w_up.detach(),
        )
        for layer in INSERTION_LAYERS
    }
    for reader in readers.values():
        reader.freeze()
    write_json(out / "architecture_manifest.json", architecture_manifest(readers[PRIMARY_LAYER]))

    log("TASK 1 attention implementation parity (memory absent / force_no_memory)")
    semantic_dev = families[FAMILY_SEMANTIC_DEV]
    probe_user = str(semantic_dev[0]["pairs"][-1][0].get("content", ""))
    probe_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, probe_user)))
    equivalence_ok = True
    parity_rows: list[dict[str, Any]] = []
    for layer in INSERTION_LAYERS:
        with ReaderRuntime(
            decoder=decoder, tokenizer=tokenizer, reader=readers[layer], pca=pca
        ) as runtime:
            row = baseline_equivalence(runtime, probe_ids)
        parity_rows.append(row)
        equivalence_ok = equivalence_ok and bool(row["passed"])
        log(
            f"        layer {layer}: fnm={row['force_no_memory_max_abs_logit_delta']:.3e} "
            f"absent={row['memory_absent_max_abs_logit_delta']:.3e} "
            f"live={row['live_memory_max_abs_logit_delta']:.3e}"
        )
    write_json(
        out / "native_attention_parity.json",
        {"rows": parity_rows, "passed": equivalence_ok, "tolerance": 0.0},
    )
    if not equivalence_ok:
        raise InvalidConfigError("no-memory logits equivalence failed; wrapper is not transparent")

    native_rows: list[dict[str, Any]] = []
    native_summaries: list[dict[str, Any]] = []
    selected_layer: int | None = None
    native_selective_pass = False
    stop_reason: str | None = None
    log("TASK 2 native-KV mechanical canary (layer 20 then 28)")
    for layer in INSERTION_LAYERS:
        with ReaderRuntime(
            decoder=decoder, tokenizer=tokenizer, reader=readers[layer], pca=pca
        ) as runtime:
            result = run_native_battery(
                runtime,
                canary_bindings,
                thresholds=thresholds,
                phase="native",
                bank_name="development_canary",
            )
        native_rows.extend(cast(list[dict[str, Any]], result.pop("rows")))
        native_summaries.append(result)
        log(_nonce_summary_line(result))
        if bool(result["selective_pass"]):
            selected_layer = int(layer)
            native_selective_pass = True
            log(f"        native SELECTIVE_PASS at layer {layer}; freeze this depth")
            break
        _free_cuda()
    _write_csv(out / "native_kv_oracle_results.csv", native_rows)
    if not native_selective_pass:
        stop_reason = CLASS_B
        log("STOP: NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED")
        selected_layer = None

    compact_rows: list[dict[str, Any]] = []
    compact_summaries: list[dict[str, Any]] = []
    compact_zero_param_pass = False
    reader_trained = False
    value_path = VALUE_PATH_ZERO_PARAM
    training_manifest: dict[str, Any] = {
        "ran": False,
        "policy": freeze_bridge_training_policy(),
        "runs": [],
    }
    nonce_rows: list[dict[str, Any]] = []
    nonce_summaries: list[dict[str, Any]] = []
    compact_qual_pass = False

    if native_selective_pass and selected_layer is not None:
        log(f"TASK 3 compact E -> K/V zero-parameter canary at layer {selected_layer}")
        with ReaderRuntime(
            decoder=decoder,
            tokenizer=tokenizer,
            reader=readers[int(selected_layer)],
            pca=pca,
        ) as runtime:
            result = run_compact_battery(
                runtime,
                canary_bindings,
                pca=pca,
                alt_b=alt_b,
                thresholds=thresholds,
                phase="zero_param",
                bank_name="development_canary",
            )
        compact_rows.extend(cast(list[dict[str, Any]], result.pop("rows")))
        compact_summaries.append(result)
        compact_zero_param_pass = bool(result["selective_pass"])
        log(_nonce_summary_line(result))
        if compact_zero_param_pass:
            log("        zero-parameter compact-derived K/V SELECTIVE_PASS")
        else:
            log("TASK 4 optional linear K/V bridge (native passed; compact zero-param failed)")
            encoded_pool = encode_training_pool(decoder, train_cues, train_answers, pca, alt_b)
            reader_dir = out / "reader_static"
            reader_dir.mkdir(parents=True, exist_ok=True)
            layer = int(selected_layer)
            readers[layer].enable_adapter()
            readers[layer].reset_declared_init()
            readers[layer].unfreeze_adapter()
            with ReaderRuntime(
                decoder=decoder, tokenizer=tokenizer, reader=readers[layer], pca=pca
            ) as runtime:
                run_payload = train_kv_bridge_with_ids(
                    runtime,
                    pool=encoded_pool,
                    cue_ids=train_cues,
                    answer_ids=train_answers,
                    log=log,
                )
            checkpoint = reader_dir / f"adapter_layer_{layer}.pt"
            torch.save(readers[layer].static_state_dict(), checkpoint)
            run_payload["checkpoint_sha256"] = sha256_file(checkpoint)
            cast(list[dict[str, Any]], training_manifest["runs"]).append(run_payload)
            reader_trained = True
            value_path = VALUE_PATH_ADAPTER
            training_manifest["ran"] = True
        if compact_rows:
            _write_csv(out / "compact_kv_bridge_canary.csv", compact_rows)
        log(f"TASK 5 fresh compact nonce qualification at layer {selected_layer}")
        with ReaderRuntime(
            decoder=decoder,
            tokenizer=tokenizer,
            reader=readers[int(selected_layer)],
            pca=pca,
        ) as runtime:
            result = run_compact_battery(
                runtime,
                qual_bindings,
                pca=pca,
                alt_b=alt_b,
                thresholds=thresholds,
                phase="qualification",
                bank_name="qualification",
            )
        nonce_rows.extend(cast(list[dict[str, Any]], result.pop("rows")))
        nonce_summaries.append(result)
        compact_qual_pass = bool(result["selective_pass"])
        log(_nonce_summary_line(result))
        if not compact_qual_pass:
            stop_reason = CLASS_D if reader_trained or compact_zero_param_pass else CLASS_C
            if not compact_zero_param_pass and not reader_trained:
                stop_reason = CLASS_C
    else:
        _empty_skip_csv(out / "compact_kv_bridge_canary.csv", stop_reason or CLASS_B)
    write_json(out / "kv_bridge_training_manifest.json", training_manifest)
    if nonce_rows:
        _write_csv(out / "compact_nonce_qualification.csv", nonce_rows)
    else:
        _empty_skip_csv(out / "compact_nonce_qualification.csv", stop_reason or "not_reached")
    if compact_rows and native_selective_pass:
        pass
    elif native_selective_pass and not compact_rows:
        _empty_skip_csv(out / "compact_kv_bridge_canary.csv", stop_reason or "not_reached")

    if compact_qual_pass and selected_layer is not None:
        log("TASK 6 value-identity intervention matrix")
        with ReaderRuntime(
            decoder=decoder,
            tokenizer=tokenizer,
            reader=readers[int(selected_layer)],
            pca=pca,
        ) as runtime:
            intervention_rows = run_value_identity_matrix(
                runtime, qual_bindings, pca=pca, alt_b=alt_b
            )
        _write_csv(out / "value_identity_interventions.csv", intervention_rows)
    else:
        _empty_skip_csv(out / "value_identity_interventions.csv", stop_reason or "not_reached")

    single_rows: list[dict[str, Any]] = []
    semantic_single_pass = False
    single_summary: dict[str, Any] = {"ran": False, "reason": stop_reason or "not_reached"}
    no_mem_cache: dict[str, dict[str, Any]] = {}
    free_n_cache: dict[str, dict[str, Any]] = {}
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    free_cache_path = cache_dir / "free_no_memory.json"
    if compact_qual_pass and selected_layer is not None:
        log(f"TASK 7 semantic single-slot state existence at layer {selected_layer}")
        with ReaderRuntime(
            decoder=decoder,
            tokenizer=tokenizer,
            reader=readers[int(selected_layer)],
            pca=pca,
        ) as runtime:
            single_summary = run_single_slot_stage(
                runtime,
                semantic_dev,
                pca=pca,
                no_mem_cache=no_mem_cache,
                free_n_cache=free_n_cache,
                free_cache_path=free_cache_path,
                rows=single_rows,
                log=log,
            )
        semantic_single_pass = bool(single_summary["passed"])
        if not semantic_single_pass:
            stop_reason = CLASS_E
    if single_rows:
        _write_csv(out / "semantic_single_slot.csv", single_rows)
    else:
        _empty_skip_csv(out / "semantic_single_slot.csv", stop_reason or "not_reached")

    multi_rows: list[dict[str, Any]] = []
    semantic_multi_pass = False
    multi_summary: dict[str, Any] = {"ran": False, "reason": stop_reason or "not_reached"}
    if semantic_single_pass and selected_layer is not None:
        log(f"TASK 8 semantic multi-slot at layer {selected_layer}")
        with ReaderRuntime(
            decoder=decoder,
            tokenizer=tokenizer,
            reader=readers[int(selected_layer)],
            pca=pca,
        ) as runtime:
            multi_summary = run_multi_slot(
                runtime,
                semantic_dev,
                pca=pca,
                no_mem_cache=no_mem_cache,
                rows=multi_rows,
                log=log,
            )
        semantic_multi_pass = bool(multi_summary["passed"])
        if not semantic_multi_pass:
            stop_reason = CLASS_F
    if multi_rows:
        _write_csv(out / "semantic_multi_slot.csv", multi_rows)
    else:
        _empty_skip_csv(out / "semantic_multi_slot.csv", stop_reason or "not_reached")

    restore_payload: dict[str, Any] = {"ran": False, "reason": stop_reason or "not_reached"}
    ephemeral_payload: dict[str, Any] = {
        "work_package": WORK_PACKAGE,
        "ephemeral_tensors": ephemeral_tensor_manifest(),
        "ran": False,
    }
    boundary_ok: bool | None = None
    reader_dir = out / "reader_static"
    reader_dir.mkdir(parents=True, exist_ok=True)
    if semantic_multi_pass and selected_layer is not None:
        log("TASK 9 hard POM boundary")
        restore_payload, ephemeral_payload = run_pom_boundary(
            decoder=decoder,
            tokenizer=tokenizer,
            chassis=chassis,
            reader=readers[int(selected_layer)],
            pca=pca,
            alt_b=alt_b,
            qual_bindings=qual_bindings,
            hist=semantic_dev[0],
            out=out,
            reader_dir=reader_dir,
            log=log,
        )
        boundary_ok = bool(restore_payload.get("ok"))
        if not boundary_ok:
            stop_reason = CLASS_G
    write_json(out / "restore_replay.json", restore_payload)
    write_json(out / "ephemeral_kv_audit.json", ephemeral_payload)

    retained = [
        name for layer in INSERTION_LAYERS for name in assert_no_ephemeral_retention(readers[layer])
    ]
    ephemeral_ok = retained == []
    if ephemeral_payload.get("ran"):
        ephemeral_ok = retained == [] and bool(ephemeral_payload.get("ok"))
    hidden_undeclared = chassis.hidden_carrier_scan()
    hidden_ok = hidden_undeclared == []
    write_json(
        out / "hidden_carrier_audit.json",
        {
            "undeclared": hidden_undeclared,
            "ok": hidden_ok,
            "status": "PASS_declared_only" if hidden_ok else "FAIL",
            "reader_retained_ephemeral": retained,
            "reader_static_parameters_declared": True,
            "memory_derived_kv_classification": "ephemeral_current_forward_tensor",
            "ordinary_generation_kv_classification": "ephemeral_current_call_tensor",
        },
    )
    census = census_state(chassis.state)
    compact_n = compact_es_bytes(chassis.state)
    logical = census.as_dict()["logical_bytes_by_class"]
    write_json(
        out / "state_census.json",
        {
            **census.as_dict(),
            "compact_bytes": compact_n,
            "e_logical_bytes_live": logical.get("E"),
            "s_logical_bytes_live": logical.get("S"),
            "e_logical_bytes_expected": 131456,
            "s_logical_bytes_expected": 128,
            "expected_total_order": 131584,
            "native_4096_present": native_4096_present(chassis.state),
            "kv_bridge_is_static_parameter": True,
            "memory_derived_kv_crosses_boundary": False,
            "ordinary_attention_kv_crosses_boundary": False,
            "optimizer_state_present": False,
            "hard_ceiling": HARD_CEILING_BYTES,
            "schema": G01_8B_SCHEMA_VERSION,
            "within_ceiling": compact_n <= HARD_CEILING_BYTES,
            "additional_persistent_field_added": False,
        },
    )

    primary = classify_primary(
        hidden_carrier_ok=hidden_ok,
        ephemeral_ok=ephemeral_ok,
        native_selective_pass=native_selective_pass,
        compact_zero_param_pass=compact_zero_param_pass,
        compact_qual_pass=compact_qual_pass,
        reader_trained=reader_trained,
        semantic_single_pass=semantic_single_pass,
        semantic_multi_pass=semantic_multi_pass,
        boundary_ok=boundary_ok,
    )
    write_json(
        out / "scientific_classification.json",
        {
            "primary": primary,
            "allowed_classes": [
                "MEMORY_DERIVED_KV_SELECTIVE_SEMANTIC_PASS",
                "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED",
                "COMPACT_TO_NATIVE_KV_BRIDGE_NOT_QUALIFIED",
                "MEMORY_DERIVED_KV_NONCE_GENERALIZATION_FAILURE",
                "MEMORY_DERIVED_KV_SEMANTIC_STATE_FAILURE",
                "MEMORY_DERIVED_KV_MULTI_SLOT_SEMANTIC_FAILURE",
                "MEMORY_DERIVED_KV_POM_BOUNDARY_FAILURE",
                "INVALID_HIDDEN_CARRIER_OR_LEAKAGE",
            ],
            "reader_name": READER_NAME,
            "reader_family": READER_FAMILY,
            "value_path": value_path,
            "backbone": pin_payload(),
            "insertion_layers": list(INSERTION_LAYERS),
            "selected_layer": selected_layer,
            "native_selective_pass": native_selective_pass,
            "compact_zero_param_pass": compact_zero_param_pass,
            "compact_qual_pass": compact_qual_pass,
            "semantic_single_pass": semantic_single_pass,
            "semantic_multi_pass": semantic_multi_pass,
            "reader_trained": reader_trained,
            "pom_boundary_ok": boundary_ok,
            "hidden_carrier_ok": hidden_ok,
            "ephemeral_ok": ephemeral_ok,
            "baseline_equivalence_ok": equivalence_ok,
            "native_summaries": native_summaries,
            "compact_canary_summaries": compact_summaries,
            "nonce_summaries": nonce_summaries,
            "single_slot_summary": single_summary,
            "multi_slot_summary": multi_summary,
            "entry_primary_unaltered": ENTRY_PRIMARY,
            "ri01_primary_unaltered": RI01_PRIMARY,
            "ri02_primary_unaltered": RI02_PRIMARY,
            "g00_d02_primary_unaltered": G00_D02_PRIMARY,
            "legacy_reader_status": LEGACY_READER_NAME,
            "cross_attention_reader_v1_status": CROSS_ATTENTION_STATUS,
            "structured_readback_v2_status": STRUCTURED_READBACK_STATUS,
            "does_not_rewrite_ri01": True,
            "does_not_rewrite_ri02": True,
            "trained_semantic_writer": False,
            "trained_governance": False,
            "trained_fevg": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "completed": True,
        },
    )
    write_json(out / "next_stage_readiness.json", next_stage_for(primary))
    verify_sealed(entry_snap, G00_D01_R01_REQUIRED_ARTIFACTS, entry_dir())
    verify_sealed(ri01_snap, RI01_REQUIRED_ARTIFACTS, ri01_dir())
    verify_sealed(ri02_snap, RI02_REQUIRED_ARTIFACTS, ri02_dir())
    verify_sealed(d02_snap, G00_D02_REQUIRED_ARTIFACTS, g00_d02_dir())
    recheck_sealed(prior)

    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    peak = _peak_alloc_bytes()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    write_json(
        out / "resource_snapshot.json",
        {
            "accelerator_hours": hours,
            "failed_run_compute_hours": 0.0,
            "wall_time_s": wall,
            "peak_vram_bytes": peak,
            "gpu_name": gpu_name,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "charged_usd_not_estimated": True,
            "charged_usd_status": CHARGED_STATUS_PENDING,
            "hard_stop_usd": HARD_STOP_USD,
            "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
            "remote_api": {
                "provider_reported": False,
                "cost_usd": None,
                "n_calls": 0,
                "judge_required": False,
                "estimated": False,
            },
        },
    )
    write_json(
        out / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "status": "PASS" if primary == CLASS_A else "FAIL",
            "primary": primary,
            "reader_name": READER_NAME,
            "selected_layer": selected_layer,
            "value_path": value_path,
            "reader_trained": reader_trained,
            "entry_primary_unaltered": ENTRY_PRIMARY,
            "ri01_primary_unaltered": RI01_PRIMARY,
            "ri02_primary_unaltered": RI02_PRIMARY,
            "legacy_reader_status": LEGACY_READER_NAME,
            "cross_attention_reader_v1_status": CROSS_ATTENTION_STATUS,
            "structured_readback_v2_status": STRUCTURED_READBACK_STATUS,
            "native_selective_pass": native_selective_pass,
            "compact_qual_pass": compact_qual_pass,
            "semantic_single_pass": semantic_single_pass,
            "semantic_multi_pass": semantic_multi_pass,
            "pom_boundary_ok": boundary_ok,
            "trained_semantic_writer": False,
            "trained_governance": False,
            "trained_fevg": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
        },
    )
    records = [
        file_record(out / name, git_tracked=name != "manifest.json")
        for name in REQUIRED_ARTIFACTS[:-1]
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package=WORK_PACKAGE)
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-RI03 ephemeral memory-derived K/V reader design, "
                    "implementation and oracle qualification; USD not estimated"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                gpu_name=gpu_name,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    decoder.assert_still_frozen()
    return {"out_dir": str(out), "summary": json.loads((out / "summary.json").read_text())}


def main() -> int:
    payload = run_g01_d01f4_ri03()
    json.dump({"ok": True, **payload["summary"], "out_dir": payload["out_dir"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
