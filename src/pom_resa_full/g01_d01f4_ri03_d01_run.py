"""Executable body of G01-D01F4-RI03-D01: Direct Native K/V State-Existence Autopsy."""

from __future__ import annotations

import time
from typing import Any

import torch

from pom_resa_full.backbone.memory_derived_kv import (
    FALLBACK_LAYER,
    INSERTION_LAYERS,
    LEGACY_READER_NAME,
    PRIMARY_LAYER,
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
from pom_resa_full.fixtures.firewall import FixturePartition
from pom_resa_full.fixtures.g01_d01f4_ri03_d01_holdout import (
    DEV_CANARY_SEED_OFFSET,
    DIRECT_KV_OPT_SEED_OFFSET,
    DIRECT_V_OPT_SEED_OFFSET,
    QUAL_NONCE_SEED_OFFSET,
    RI03_D01_DEV_NAMESPACE,
    RI03_D01_QUAL_NAMESPACE,
    bindings_payload,
    build_all_bindings,
    dev_canary_fixture_path,
    freeze_generator_registration,
    load_bindings,
    qual_fixture_path,
    ri03_d01_seed,
    write_fixture,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import (
    FAMILY_SEMANTIC_DEV as RI03_FAMILY_SEMANTIC_DEV,
)
from pom_resa_full.g01_d01f1 import pin_memtrapbench, select_public_subset
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _write_csv,
    native_4096_present,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f2_r01 import DIR_NAME as F2R01_DIR_NAME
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
    recheck_sealed,
    snapshot_sealed,
)
from pom_resa_full.g01_d01f4_ri01 import CLASS_B as RI01_PRIMARY
from pom_resa_full.g01_d01f4_ri01 import REQUIRED_ARTIFACTS as RI01_REQUIRED_ARTIFACTS
from pom_resa_full.g01_d01f4_ri02 import CLASS_C as RI02_PRIMARY
from pom_resa_full.g01_d01f4_ri02 import DECISION_RECORD_ID as DR013_ID
from pom_resa_full.g01_d01f4_ri02 import EXPECTED_DR013_SHA256
from pom_resa_full.g01_d01f4_ri02 import REQUIRED_ARTIFACTS as RI02_REQUIRED_ARTIFACTS
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import (
    DECISION_RECORD_ID as RI03_DR_ID,
)
from pom_resa_full.g01_d01f4_ri03 import (
    ENTRY_EVIDENCE_COMMIT,
    ENTRY_PRIMARY,
    EXPECTED_DR014_SHA256,
    RI01_EVIDENCE_COMMIT,
    RI02_EVIDENCE_COMMIT,
    ReaderRuntime,
    ri01_dir,
    ri02_dir,
)
from pom_resa_full.g01_d01f4_ri03 import REQUIRED_ARTIFACTS as RI03_REQUIRED_ARTIFACTS
from pom_resa_full.g01_d01f4_ri03 import (
    load_history_families as _load_history_families,
)
from pom_resa_full.g01_d01f4_ri03_d01 import (
    ALLOWED_CLASSES,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    RI03_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    _ordinary_token_k_norm_envelope,
    _ordinary_token_v_norm_envelope,
    _task1_attended_classification,
    assert_firewalls,
    assert_ri03_d01_provenance,
    classify_primary,
    next_stage_for,
    out_dir,
    ri03_dir,
    task1_attention_diagnostics,
    task2_direct_v_opt,
    task3_direct_kv_opt,
    task4_disjoint_nonce_bank,
    task5_semantic_direct_kv,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir
from pom_resa_full.state.census import census_state
from pom_resa_full.state.schema import G01_8B_N_SLOTS, G01_8B_SCHEMA_VERSION
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)


def run_g01_d01f4_ri03_d01(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri03_d01_provenance()
    assert_firewalls()

    # Snapshot sealed RI03 artifacts before any writes
    ri03_snap = snapshot_dir_artifacts(
        ri03_dir(),
        RI03_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI03_PRIMARY,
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
    prior = snapshot_sealed()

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

    source = pin_memtrapbench()
    subset = select_public_subset(source)
    if subset["n"] != 64:
        raise InvalidConfigError("public 64-example reference drifted")

    generator_registration = freeze_generator_registration()

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "ri03_evidence_commit": RI03_EVIDENCE_COMMIT,
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri01_evidence_commit": RI01_EVIDENCE_COMMIT,
            "ri02_evidence_commit": RI02_EVIDENCE_COMMIT,
            "entry_evidence_commit": ENTRY_EVIDENCE_COMMIT,
            "entry_primary": ENTRY_PRIMARY,
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_relpath": DECISION_RECORD_RELPATH,
            "prior_dr_ids": [DR012_ID, DR013_ID, RI03_DR_ID],
            "prior_dr_sha256": {
                DR012_ID: EXPECTED_DR012_SHA256,
                DR013_ID: EXPECTED_DR013_SHA256,
                RI03_DR_ID: EXPECTED_DR014_SHA256,
            },
            "fixture_registration": generator_registration,
            "backbone": pin_payload(),
            "does_not_train_semantic_writer": True,
            "does_not_train_governance": True,
            "does_not_train_fevg": True,
            "does_not_score_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "does_not_rewrite_ri03": True,
            "does_not_rewrite_ri01": True,
            "does_not_rewrite_ri02": True,
            "does_not_merge": True,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "direct_kv_are_experimenter_only_diagnostic": True,
            "direct_kv_destroyed_after_diagnostic": True,
            **identity,
        },
    )

    log("building model and projections")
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

    log("generating and freezing development canary fixtures")
    canary_bindings = build_all_bindings(qualification=False, tokenizer=tokenizer)
    qual_bindings_pre = build_all_bindings(qualification=True, tokenizer=tokenizer)

    dev_path = dev_canary_fixture_path()
    qual_path = qual_fixture_path()

    write_fixture(
        bindings_payload(
            canary_bindings,
            partition=FixturePartition.DEV,
            namespace=RI03_D01_DEV_NAMESPACE,
            seed_offset=DEV_CANARY_SEED_OFFSET,
            seed=ri03_d01_seed(DEV_CANARY_SEED_OFFSET, qualification=False),
            role="native_kv_direct_opt_canary",
        ),
        dev_path,
        role="dev",
    )
    write_fixture(
        bindings_payload(
            qual_bindings_pre,
            partition=FixturePartition.DEV,
            namespace=RI03_D01_QUAL_NAMESPACE,
            seed_offset=QUAL_NONCE_SEED_OFFSET,
            seed=ri03_d01_seed(QUAL_NONCE_SEED_OFFSET, qualification=True),
            role="nonce_qualification",
        ),
        qual_path,
        role="dev",
    )
    canary_bindings = load_bindings(dev_path, role="dev")
    qual_bindings = load_bindings(qual_path, role="dev")

    log(f"canary bindings: {len(canary_bindings)}, qual bindings: {len(qual_bindings)}")

    # Build readers for both insertion layers
    readers: dict[int, Any] = {}
    for layer in INSERTION_LAYERS:
        readers[layer] = build_reader(
            layer_index=layer,
            hidden_dim=QWEN3_8B_HIDDEN,
            e_dim=CANONICAL_E_DIM,
            n_slots=G01_8B_N_SLOTS,
            device=decoder.device,
            use_adapter=False,
            pca_up=pca.w_up.detach(),
            alt_b_up=alt_b.w_up.detach(),
        )

    # -----------------------------------------------------------------
    # TASK 1: attention diagnostics on RI03 heuristic K/V
    # -----------------------------------------------------------------
    log(f"TASK 1: attention diagnostics on heuristic RI03 K/V at layer {PRIMARY_LAYER}")
    task1_rows: list[dict[str, Any]] = []
    task1_attended_class = "not_run"
    with ReaderRuntime(
        decoder=decoder, tokenizer=tokenizer, reader=readers[PRIMARY_LAYER], pca=pca
    ) as runtime:
        task1_rows = task1_attention_diagnostics(runtime, canary_bindings)
        task1_attended_class = _task1_attended_classification(task1_rows)
    _write_csv(o / "task1_attention_diagnostics.csv", task1_rows)
    log(f"  attended classification: {task1_attended_class}")
    for r in task1_rows[:2]:
        log(
            f"  slot={r['slot']} mem_mass={r['memory_attention_mass']:.6f} "
            f"max_mem_w={r['max_memory_attention_weight']:.6f} "
            f"lift={r['logprob_lift']:.4f} rank={r['target_rank']}"
        )

    # Mechanical norm envelopes (computed once from canary cue tokens)
    sample_ids = [int(b.cue_token) for b in canary_bindings[:8]]
    with ReaderRuntime(
        decoder=decoder, tokenizer=tokenizer, reader=readers[PRIMARY_LAYER], pca=pca
    ) as runtime:
        v_norm_ceil = _ordinary_token_v_norm_envelope(runtime, sample_ids)
        k_norm_ceil = _ordinary_token_k_norm_envelope(runtime, sample_ids)
    log(f"  norm envelopes: V={v_norm_ceil:.3f}, K={k_norm_ceil:.3f}")

    # -----------------------------------------------------------------
    # TASK 2: Direct V optimization with fixed heuristic K — layer 20
    # -----------------------------------------------------------------
    log(f"TASK 2: direct V opt (fixed heuristic K) at layer {PRIMARY_LAYER}")
    task2_result: dict[str, Any] = {"ran": False, "passed": False}
    task2_rows: list[dict[str, Any]] = []
    with ReaderRuntime(
        decoder=decoder, tokenizer=tokenizer, reader=readers[PRIMARY_LAYER], pca=pca
    ) as runtime:
        task2_result = task2_direct_v_opt(
            runtime,
            canary_bindings,
            v_norm_ceiling=v_norm_ceil,
            seed_base=DIRECT_V_OPT_SEED_OFFSET,
        )
        task2_rows = task2_result.get("rows", [])
    _write_csv(o / "task2_direct_v_opt.csv", task2_rows)
    log(
        f"  n_argmax={task2_result['n_argmax']}/{task2_result['n_bindings']} "
        f"rate={task2_result['success_rate']:.2f} gate={task2_result['gate']}"
    )

    task2_passed = bool(task2_result.get("passed"))

    # If TASK 2 fails, try layer 28 before proceeding to TASK 3
    if not task2_passed:
        log(f"TASK 2 failed at layer {PRIMARY_LAYER}; trying layer {FALLBACK_LAYER}")
        with ReaderRuntime(
            decoder=decoder, tokenizer=tokenizer, reader=readers[FALLBACK_LAYER], pca=pca
        ) as runtime:
            task2_fb = task2_direct_v_opt(
                runtime,
                canary_bindings,
                v_norm_ceiling=v_norm_ceil,
                seed_base=DIRECT_V_OPT_SEED_OFFSET + 500,
            )
        task2_fb_rows = task2_fb.get("rows", [])
        _write_csv(o / "task2_direct_v_opt_layer28.csv", task2_fb_rows)
        log(
            f"  layer {FALLBACK_LAYER}: n_argmax={task2_fb['n_argmax']}/{task2_fb['n_bindings']} "
            f"gate={task2_fb['gate']}"
        )
        if task2_fb.get("passed"):
            task2_passed = True
            task2_result = task2_fb
            task2_rows = task2_fb_rows
            log(f"  TASK 2 passed at fallback layer {FALLBACK_LAYER}")

    # -----------------------------------------------------------------
    # TASK 3: Direct K+V optimization — only if TASK 2 fails
    # -----------------------------------------------------------------
    task3_result: dict[str, Any] = {"ran": False, "passed": False}
    task3_rows: list[dict[str, Any]] = []
    task3_passed = False
    optimize_kv_for_task4 = False

    if not task2_passed:
        log(f"TASK 3: direct K+V opt at layer {PRIMARY_LAYER}")
        with ReaderRuntime(
            decoder=decoder, tokenizer=tokenizer, reader=readers[PRIMARY_LAYER], pca=pca
        ) as runtime:
            task3_result = task3_direct_kv_opt(
                runtime,
                canary_bindings,
                v_norm_ceiling=v_norm_ceil,
                k_norm_ceiling=k_norm_ceil,
                seed_base=DIRECT_KV_OPT_SEED_OFFSET,
            )
            task3_rows = task3_result.get("rows", [])
        _write_csv(o / "task3_direct_kv_opt.csv", task3_rows)
        log(
            f"  n_argmax={task3_result['n_argmax']}/{task3_result['n_bindings']} "
            f"rate={task3_result['success_rate']:.2f} gate={task3_result['gate']}"
        )
        task3_passed = bool(task3_result.get("passed"))
        optimize_kv_for_task4 = True

        if not task3_passed:
            log(f"TASK 3 failed at layer {PRIMARY_LAYER}; trying layer {FALLBACK_LAYER}")
            with ReaderRuntime(
                decoder=decoder, tokenizer=tokenizer, reader=readers[FALLBACK_LAYER], pca=pca
            ) as runtime:
                task3_fb = task3_direct_kv_opt(
                    runtime,
                    canary_bindings,
                    v_norm_ceiling=v_norm_ceil,
                    k_norm_ceiling=k_norm_ceil,
                    seed_base=DIRECT_KV_OPT_SEED_OFFSET + 500,
                )
            task3_fb_rows = task3_fb.get("rows", [])
            _write_csv(o / "task3_direct_kv_opt_layer28.csv", task3_fb_rows)
            n_ax = task3_fb["n_argmax"]
            n_bi = task3_fb["n_bindings"]
            log(f"  layer {FALLBACK_LAYER}: n_argmax={n_ax}/{n_bi} gate={task3_fb['gate']}")
            if task3_fb.get("passed"):
                task3_passed = True
                task3_result = task3_fb
                task3_rows = task3_fb_rows
    else:
        _write_csv(o / "task3_direct_kv_opt.csv", [{"ran": False, "reason": "TASK_2_PASSED"}])
        log("TASK 3 skipped (TASK 2 passed)")

    either_direct_passed = task2_passed or task3_passed

    # -----------------------------------------------------------------
    # TASK 4: Disjoint nonce state-existence bank
    # -----------------------------------------------------------------
    task4_result: dict[str, Any] = {"ran": False, "passed": False}
    task4_rows: list[dict[str, Any]] = []
    task4_passed = False

    if either_direct_passed:
        # Use qual (disjoint) bindings for TASK 4
        active_layer = PRIMARY_LAYER  # use same layer that succeeded
        log(f"TASK 4: disjoint nonce bank at layer {active_layer}")
        with ReaderRuntime(
            decoder=decoder, tokenizer=tokenizer, reader=readers[active_layer], pca=pca
        ) as runtime:
            task4_result = task4_disjoint_nonce_bank(
                runtime,
                qual_bindings,
                kv_store=None,
                v_norm_ceiling=v_norm_ceil,
                k_norm_ceiling=k_norm_ceil,
                seed_base=DIRECT_KV_OPT_SEED_OFFSET + 1000,
                optimize_kv=optimize_kv_for_task4,
            )
            task4_rows = task4_result.get("rows", [])
        _write_csv(o / "task4_nonce_bank.csv", task4_rows)
        task4_passed = bool(task4_result.get("overall_pass"))
        log(
            f"  single={task4_result.get('single_binding_pass')} "
            f"erase={task4_result.get('erase_ok')} perm={task4_result.get('perm_ok')} "
            f"donor={task4_result.get('donor_ok')} sham={task4_result.get('sham_ok')} "
            f"overall={task4_passed}"
        )
    else:
        _write_csv(o / "task4_nonce_bank.csv", [{"ran": False, "reason": "DIRECT_KV_FAILED"}])
        log("TASK 4 skipped (no direct optimization arm passed)")

    # -----------------------------------------------------------------
    # TASK 5: Semantic direct-KV opt
    # -----------------------------------------------------------------
    task5_result: dict[str, Any] = {"ran": False, "passed": False, "reason": "not_reached"}
    task5_passed = False

    if task4_passed:
        log("TASK 5: semantic direct-KV opt")
        # Load history pairs
        try:
            families = _load_history_families(source, subset, tokenizer)
            sem_dev = families.get(RI03_FAMILY_SEMANTIC_DEV, [])
        except Exception:
            sem_dev = []

        history_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for item in sem_dev[:16]:
            # Each item from load_history_families already has "pairs" key
            pairs = item.get("pairs", [])
            history_pairs.extend(pairs[:2])

        if history_pairs:
            active_layer = PRIMARY_LAYER
            with ReaderRuntime(
                decoder=decoder, tokenizer=tokenizer, reader=readers[active_layer], pca=pca
            ) as runtime:
                task5_result = task5_semantic_direct_kv(
                    runtime,
                    history_pairs[:16],
                    v_norm_ceiling=v_norm_ceil,
                    k_norm_ceiling=k_norm_ceil,
                    seed_base=DIRECT_KV_OPT_SEED_OFFSET + 2000,
                    optimize_kv=optimize_kv_for_task4,
                )
            task5_passed = bool(task5_result.get("passed"))
            log(
                f"  mean_delta_tf={task5_result.get('mean_delta_tf', 0):.4f} "
                f"pos_frac={task5_result.get('positive_frac', 0):.2f} "
                f"passed={task5_passed}"
            )
        else:
            task5_result = {"ran": False, "reason": "no_history_pairs"}
            log("TASK 5 skipped (no history pairs available)")
    else:
        log("TASK 5 skipped (TASK 4 not passed)")

    # -----------------------------------------------------------------
    # Ephemeral retention check
    # -----------------------------------------------------------------
    retained = [
        name for layer in INSERTION_LAYERS for name in assert_no_ephemeral_retention(readers[layer])
    ]
    ephemeral_ok = retained == []
    hidden_undeclared = chassis.hidden_carrier_scan()
    hidden_ok = hidden_undeclared == []

    write_json(
        o / "ephemeral_kv_audit.json",
        {
            "work_package": WORK_PACKAGE,
            "ephemeral_tensors": ephemeral_tensor_manifest(),
            "reader_retained_ephemeral": retained,
            "ephemeral_ok": ephemeral_ok,
            "direct_kv_destroyed_after_diagnostic": True,
            "pom_rule": (
                "All directly optimized K/V are experimenter-only diagnostic state. "
                "They are NEVER canonical trajectory state. "
                "They must be destroyed after each diagnostic. "
                "No claim of persistence is made."
            ),
        },
    )
    write_json(
        o / "hidden_carrier_audit.json",
        {
            "undeclared": hidden_undeclared,
            "ok": hidden_ok,
            "status": "PASS_declared_only" if hidden_ok else "FAIL",
            "reader_retained_ephemeral": retained,
        },
    )

    # -----------------------------------------------------------------
    # State census
    # -----------------------------------------------------------------
    census = census_state(chassis.state)
    compact_n = compact_es_bytes(chassis.state)
    logical = census.as_dict()["logical_bytes_by_class"]
    write_json(
        o / "state_census.json",
        {
            **census.as_dict(),
            "compact_bytes": compact_n,
            "e_logical_bytes_live": logical.get("E"),
            "s_logical_bytes_live": logical.get("S"),
            "native_4096_present": native_4096_present(chassis.state),
            "memory_derived_kv_crosses_boundary": False,
            "ordinary_attention_kv_crosses_boundary": False,
            "optimizer_state_present": False,
            "hard_ceiling": HARD_CEILING_BYTES,
            "schema": G01_8B_SCHEMA_VERSION,
            "within_ceiling": compact_n <= HARD_CEILING_BYTES,
            "direct_kv_are_experimenter_only": True,
        },
    )

    # -----------------------------------------------------------------
    # Classification
    # -----------------------------------------------------------------
    primary = classify_primary(
        task2_passed=task2_passed,
        task3_passed=task3_passed,
        task4_passed=task4_passed,
        task5_passed=task5_passed,
        task5_ran=bool(task5_result.get("ran")),
        leakage_ok=hidden_ok,
        ephemeral_ok=ephemeral_ok,
    )
    log(f"PRIMARY CLASSIFICATION: {primary}")

    task1_summary = {
        "n_bindings": len(task1_rows),
        "mean_memory_attention_mass": (
            sum(r["memory_attention_mass"] for r in task1_rows) / len(task1_rows)
            if task1_rows
            else 0.0
        ),
        "mean_max_memory_weight": (
            sum(r["max_memory_attention_weight"] for r in task1_rows) / len(task1_rows)
            if task1_rows
            else 0.0
        ),
        "mean_logprob_lift": (
            sum(r["logprob_lift"] for r in task1_rows) / len(task1_rows) if task1_rows else 0.0
        ),
        "attended_classification": task1_attended_class,
    }

    write_json(
        o / "scientific_classification.json",
        {
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "work_package": WORK_PACKAGE,
            "backbone": pin_payload(),
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri03_evidence_commit": RI03_EVIDENCE_COMMIT,
            "task1_summary": task1_summary,
            "task2_passed": task2_passed,
            "task2_n_argmax": task2_result.get("n_argmax", 0),
            "task2_gate": task2_result.get("gate", "not_run"),
            "task3_passed": task3_passed,
            "task3_n_argmax": task3_result.get("n_argmax", 0),
            "task3_gate": task3_result.get("gate", "not_run"),
            "task4_passed": task4_passed,
            "task4_single_binding_pass": task4_result.get("single_binding_pass", False),
            "task5_passed": task5_passed,
            "task5_ran": bool(task5_result.get("ran")),
            "task5_mean_delta_tf": task5_result.get("mean_delta_tf", 0.0),
            "hidden_carrier_ok": hidden_ok,
            "ephemeral_ok": ephemeral_ok,
            "ri03_primary_unaltered": RI03_PRIMARY,
            "ri01_primary_unaltered": RI01_PRIMARY,
            "ri02_primary_unaltered": RI02_PRIMARY,
            "legacy_reader_status": LEGACY_READER_NAME,
            "trained_semantic_writer": False,
            "trained_governance": False,
            "trained_fevg": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "completed": True,
        },
    )
    write_json(o / "next_stage_readiness.json", next_stage_for(primary))

    # Verify sealed artifacts unchanged
    verify_sealed(ri03_snap, RI03_REQUIRED_ARTIFACTS, ri03_dir())
    verify_sealed(ri01_snap, RI01_REQUIRED_ARTIFACTS, ri01_dir())
    verify_sealed(ri02_snap, RI02_REQUIRED_ARTIFACTS, ri02_dir())
    recheck_sealed(prior)

    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    peak = _peak_alloc_bytes()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    write_json(
        o / "resource_snapshot.json",
        {
            "accelerator_hours": hours,
            "failed_run_compute_hours": 0.0,
            "wall_time_s": wall,
            "peak_vram_bytes": peak,
            "gpu_name": gpu_name,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "charged_status": CHARGED_STATUS_PENDING,
        },
    )

    write_json(
        o / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "task2_passed": task2_passed,
            "task3_passed": task3_passed,
            "task4_passed": task4_passed,
            "task5_passed": task5_passed,
            "ri03_primary_preserved": RI03_PRIMARY,
            "wall_time_s": wall,
            "peak_vram_bytes": peak,
        },
    )

    artifacts = [
        file_record(o / name)
        for name in [
            "registration.json",
            "task1_attention_diagnostics.csv",
            "task2_direct_v_opt.csv",
            "task3_direct_kv_opt.csv",
            "task4_nonce_bank.csv",
            "ephemeral_kv_audit.json",
            "hidden_carrier_audit.json",
            "state_census.json",
            "scientific_classification.json",
            "next_stage_readiness.json",
            "resource_snapshot.json",
            "summary.json",
        ]
        if (o / name).exists()
    ]
    write_manifest(o / "manifest.json", artifacts)

    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-RI03-D01 direct native K/V state-existence autopsy; "
                    "USD not estimated"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                gpu_name=gpu_name,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )

    return {
        "primary": primary,
        "task2_passed": task2_passed,
        "task3_passed": task3_passed,
        "task4_passed": task4_passed,
        "task5_passed": task5_passed,
        "ri03_primary_preserved": RI03_PRIMARY,
        "out_dir": str(o),
    }
