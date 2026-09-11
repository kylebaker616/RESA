"""Executable body of G01-D01F4-RI04-D06-R01.

Independent confirmation of frozen OBJ0-C320 only. Does not load a compiler,
optimize E, persist tokens, train a writer, select C160, run C640/OBJ1, or
open a DEV namespace.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from pom_resa_full.backbone.early_continuous_memory import (
    MEMORY_PREFIX_TEXT,
    QUERY_PREFIX_TEXT,
    READER_NAME,
    SCAFFOLD_ID,
    assemble_inputs_embeds,
    bound_row_l2,
    embedding_table_norm_stats,
    freeze_norm_ceiling,
    freeze_scaffold,
    mean_logprob_from_embeds,
    row_l2_norms,
)
from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    CONFIRM_PROBE_CATEGORIES,
    D06_C320_FRAC_CLIPPED,
    D06_C320_MEAN_RAW_L2,
    D06_C320_POST_BOUND,
    DIRECT_EOPT_GRAD_CLIP,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_NORM_CEILING,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_OBJ0_STEPS,
    FROZEN_TAU,
    GEOMETRY_DIAG_SEED_OFFSET,
    LOG_INTERVALS,
    N_CONSTRUCTION_PROBES,
    N_DIRECTION_PAIRS,
    N_PERM_TEST,
    NULL_PERM_P_MAX,
    ONE_STATE_PER_HISTORY,
    PERM_TEST_SEED_OFFSET,
    RANDOM_TOKEN_SEED_OFFSET,
    SELECTED_M,
    SHAM_LOGPROB_TOLERANCE,
    SHUFFLED_REAL_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    confirm_holdout_probes_for_side,
    construction_probes_for_side,
    family_unrelated_sources,
    freeze_generator_registration,
    study_probes_for_side,
)
from pom_resa_full.g01_d01f2_e01 import (
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _write_csv,
)
from pom_resa_full.g01_d01f2_r01 import snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f3_m01 import config_path
from pom_resa_full.g01_d01f4_g00 import encode_text
from pom_resa_full.g01_d01f4_g00_d01_r01 import ENABLE_THINKING, render_chat_prompt
from pom_resa_full.g01_d01f4_g00_d02 import ADD_GENERATION_PROMPT
from pom_resa_full.g01_d01f4_ri04_d03 import DIR_NAME as RI04_D03_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04 import D03_COMPILER_V_2048_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r03 import bootstrap_mean_ci
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import directional_pair_ok
from pom_resa_full.g01_d01f4_ri04_d05 import frozen_pair_permutation, paired_permutation_p
from pom_resa_full.g01_d01f4_ri04_d06_r01 import (
    ALLOWED_CLASSES,
    CHECKPOINT_AMENDMENT_DECISION_RECORD_ID,
    CHECKPOINT_AMENDMENT_DECISION_RECORD_RELPATH,
    CHECKPOINT_AMENDMENT_INSPECTED_DR_IDS,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    D05_EVIDENCE_COMMIT,
    D05_PRIMARY_PRESERVED,
    D05_REPORT_COMMIT,
    D05_REQUIRED_ARTIFACTS,
    D06_EVIDENCE_COMMIT,
    D06_PRIMARY_PRESERVED,
    D06_REPORT_COMMIT,
    D06_REQUIRED_ARTIFACTS,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    INTERRUPTED_FILE_SHA256,
    INTERRUPTED_FULL_CONTEXT_CSV_SHA256,
    INTERRUPTED_FULL_CONTEXT_GATES_SHA256,
    INTERRUPTED_RUN_LOG_SHA256,
    INTERRUPTED_RUNNER_SHA256,
    RECOVERY_ARTIFACTS,
    RECOVERY_DECISION_RECORD_ID,
    RECOVERY_DECISION_RECORD_RELPATH,
    RECOVERY_INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_d06_r01_provenance,
    assert_exactly_c320,
    assert_firewalls,
    assert_m_is_one,
    assert_no_c160_selection,
    assert_norm_ceiling,
    classify_primary,
    d05_dir,
    d06_dir,
    d06_obj0_source_sha256,
    exact_binomial_ci,
    expected_confirmation_fixture_payloads,
    freeze_obj0_c320_registration,
    full_context_gate,
    full_context_pair_ok,
    interruption_artifacts_present,
    mean,
    median,
    next_stage_for,
    not_reached,
    out_dir,
    practical_confirm_gate,
    prepare_d06_r01_infrastructure_recovery,
    skip_row,
)
from pom_resa_full.g01_d01f4_ri04_d06_r01_checkpoints import (
    N_EXPECTED_STATES,
    ConstructionCheckpointStore,
    resume_or_construct,
    search_reusable_prior_checkpoints,
)
from pom_resa_full.g01_d01f4_ri04_d06_run import (
    _init_m1,
    _kl_full_vocab,
    _obj0_step_loss,
    teacher_forced_logits_from_embeds,
)
from pom_resa_full.paths import artifacts_dir, repo_root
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


def render_chat_messages(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=ADD_GENERATION_PROMPT,
            enable_thinking=ENABLE_THINKING,
        )
    )


def train_frozen_obj0_c320(
    *,
    param: nn.Parameter,
    opt: torch.optim.Adam,
    decoder: Any,
    scaffold: Any,
    ceiling: float,
    probes: list[dict[str, Any]],
    context: str,
    restarted_from_zero: bool = False,
) -> dict[str, Any]:
    assert_exactly_c320(FROZEN_OBJ0_STEPS)
    assert_no_c160_selection(FROZEN_OBJ0_STEPS)
    losses: list[float] = []
    grad_norms: list[float] = []
    logged: list[dict[str, float]] = []
    last_parts = {"loss": 0.0, "kl": 0.0, "pref": 0.0, "agnostic": 0.0}
    for step in range(int(FROZEN_OBJ0_STEPS)):
        opt.zero_grad(set_to_none=True)
        loss, parts = _obj0_step_loss(
            decoder=decoder,
            scaffold=scaffold,
            param=param,
            ceiling=ceiling,
            probes=probes,
            step=step,
        )
        loss.backward()  # type: ignore[no-untyped-call]
        assert_no_backbone_grads(decoder.module, context=context)
        grad = param.grad
        grad_norm = float(grad.detach().float().norm().item()) if grad is not None else 0.0
        torch.nn.utils.clip_grad_norm_([param], DIRECT_EOPT_GRAD_CLIP)
        opt.step()
        losses.append(float(parts["loss"]))
        grad_norms.append(grad_norm)
        last_parts = parts
        if step in LOG_INTERVALS:
            logged.append(
                {
                    "step": float(step),
                    "loss": float(parts["loss"]),
                    "grad_l2": grad_norm,
                    "kl": float(parts["kl"]),
                    "pref": float(parts["pref"]),
                    "agnostic": float(parts["agnostic"]),
                }
            )
    assert_exactly_c320(len(losses))
    return {
        "steps": int(FROZEN_OBJ0_STEPS),
        "last_loss": last_parts["loss"],
        "last_kl": last_parts["kl"],
        "last_pref": last_parts["pref"],
        "last_agnostic": last_parts["agnostic"],
        "mean_grad_l2": mean(grad_norms),
        "last_grad_l2": grad_norms[-1] if grad_norms else 0.0,
        "trajectory": logged,
        "no_c160_selection": True,
        "no_early_stopping": True,
        "restarted_from_zero": bool(restarted_from_zero),
    }


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    va = a.detach().float().reshape(-1)
    vb = b.detach().float().reshape(-1)
    na = float(va.norm().item())
    nb = float(vb.norm().item())
    if na < 1.0e-12 or nb < 1.0e-12:
        return None
    return float(torch.dot(va, vb).item() / (na * nb))


def _write_placeholders(o: Path, reason: str) -> None:
    placeholder = skip_row(reason)
    csv_names = (
        "full_context_confirmation.csv",
        "construction_diagnostics.csv",
        "confirmation_results.csv",
        "sham_controls.csv",
        "empirical_real_state_controls.csv",
    )
    json_names = (
        "confirmation_fixture_manifest.json",
        "confirmation_partition_hashes.json",
        "full_context_confirmation_gates.json",
        "frozen_obj0_c320_registration.json",
        "confirmation_gates.json",
        "confirmation_family_summary.json",
        "multi_question_fidelity.json",
        "semantic_probe_category_summary.json",
        "empirical_specificity_test.json",
        "token_geometry_replication.json",
        "optimization_diagnostics.json",
    )
    for name in csv_names:
        if not (o / name).is_file():
            _write_csv(o / name, [placeholder])
    for name in json_names:
        if not (o / name).is_file():
            write_json(o / name, not_reached(reason))


def run_g01_d01f4_ri04_d06_r01(  # noqa: C901
    *, persist_ledger: bool = True, infrastructure_recovery: bool = False
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_d06_r01_provenance()
    assert_firewalls()
    d05_snap = snapshot_dir_artifacts(
        d05_dir(),
        D05_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D05_PRIMARY_PRESERVED,
    )
    d06_snap = snapshot_dir_artifacts(
        d06_dir(),
        D06_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D06_PRIMARY_PRESERVED,
    )

    o = out_dir()
    o.mkdir(parents=True, exist_ok=True)
    lock_path = o / "confirmation_scoring_opened.json"
    if lock_path.is_file():
        raise InvalidConfigError("no rerun is permitted after confirmation scoring")

    recovery_plan: dict[str, Any] | None = None
    if infrastructure_recovery or interruption_artifacts_present(o):
        if not infrastructure_recovery:
            raise InvalidConfigError(
                "interrupted D06-R01 construction artifacts are present; "
                "re-run with infrastructure_recovery=True"
            )
        recovery_plan = prepare_d06_r01_infrastructure_recovery(o)

    (o / ".gitignore").write_text(
        "snapshot/\ncache/\n*.safetensors\n*.pt\nrun.log\n", encoding="utf-8"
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
    if recovery_plan is None:
        write_json(
            o / "decision_record_pin.json",
            {
                "decision_record_id": DECISION_RECORD_ID,
                "relpath": DECISION_RECORD_RELPATH,
                "sha256": sha256_file(dr_path),
                "inspected_occupied_ids": list(INSPECTED_DR_IDS),
                "027_not_free": True,
                "allocated": DECISION_RECORD_ID,
            },
        )
        write_json(o / "frozen_obj0_c320_registration.json", freeze_obj0_c320_registration())
    else:
        for name, pinned in INTERRUPTED_FILE_SHA256.items():
            if sha256_file(o / name) != pinned:
                raise InvalidConfigError("frozen D06-R01 artifact drifted during recovery")
        recovery_dr = repo_root() / RECOVERY_DECISION_RECORD_RELPATH
        if not recovery_dr.is_file():
            raise InvalidConfigError(f"recovery decision record missing at {recovery_dr}")
        write_json(
            o / "recovery_decision_record_pin.json",
            {
                "decision_record_id": RECOVERY_DECISION_RECORD_ID,
                "relpath": RECOVERY_DECISION_RECORD_RELPATH,
                "sha256": sha256_file(recovery_dr),
                "inspected_occupied_ids": list(RECOVERY_INSPECTED_DR_IDS),
                "028_not_free": True,
                "scientific_decision_record_id": DECISION_RECORD_ID,
                "allocated": RECOVERY_DECISION_RECORD_ID,
                "does_not_change_scientific_thresholds": True,
            },
        )
        checkpoint_dr = repo_root() / CHECKPOINT_AMENDMENT_DECISION_RECORD_RELPATH
        if not checkpoint_dr.is_file():
            raise InvalidConfigError(f"checkpoint amendment missing at {checkpoint_dr}")
        write_json(
            o / "checkpoint_amendment_decision_record_pin.json",
            {
                "decision_record_id": CHECKPOINT_AMENDMENT_DECISION_RECORD_ID,
                "relpath": CHECKPOINT_AMENDMENT_DECISION_RECORD_RELPATH,
                "sha256": sha256_file(checkpoint_dr),
                "inspected_occupied_ids": list(CHECKPOINT_AMENDMENT_INSPECTED_DR_IDS),
                "029_not_free": True,
                "scientific_decision_record_id": DECISION_RECORD_ID,
                "allocated": CHECKPOINT_AMENDMENT_DECISION_RECORD_ID,
                "experimental_orchestration_only": True,
                "does_not_change_scientific_thresholds": True,
            },
        )
        log("INFRASTRUCTURE RECOVERY: M1_CONSTRUCTION_IN_PROGRESS")
        log("confirm_holdout_opened=false")
        log(f"interrupted_run_log_sha256={INTERRUPTED_RUN_LOG_SHA256}")
        log("reuse existing verified registration and fixture artifacts")
        prior = search_reusable_prior_checkpoints(o)
        log(f"reusable_prior_checkpoints={prior['reusable_prior_checkpoints']}")

    d03_path = artifacts_dir() / RI04_D03_DIR_NAME
    p2048 = d03_path / D03_COMPILER_V_2048_NAME
    compiler_sha = sha256_file(p2048) if p2048.is_file() else ""
    if compiler_sha and compiler_sha != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("frozen compiler SHA-256 drifted")

    flags: dict[str, Any] = {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "full_context_ok": None,
        "confirmation_ok": None,
        "specificity_ok": None,
        "confirmation_opened": False,
        "rerun_forbidden_after_confirmation_scoring": True,
        "infrastructure_recovery": recovery_plan is not None,
        "restarted_all_m1_from_zero": recovery_plan is not None,
        "reuse_valid_complete_c320_checkpoints": True,
        "confirm_holdout_opened": False,
    }
    epsilon_semantic = float(FROZEN_EPSILON_SEMANTIC)

    if recovery_plan is None:
        write_json(
            o / "registration.json",
            {
                "work_package": WORK_PACKAGE,
                "allowed_classes": list(ALLOWED_CLASSES),
                "d06_evidence_commit": D06_EVIDENCE_COMMIT,
                "d06_report_commit": D06_REPORT_COMMIT,
                "d06_primary_preserved": D06_PRIMARY_PRESERVED,
                "d05_evidence_commit": D05_EVIDENCE_COMMIT,
                "d05_report_commit": D05_REPORT_COMMIT,
                "d05_primary_preserved": D05_PRIMARY_PRESERVED,
                "decision_record_id": DECISION_RECORD_ID,
                "reader_name": READER_NAME,
                "scaffold_id": SCAFFOLD_ID,
                "memory_prefix_text": MEMORY_PREFIX_TEXT,
                "query_prefix_text": QUERY_PREFIX_TEXT,
                "does_not_train_compiler": True,
                "does_not_load_n8192": True,
                "does_not_optimize_e": True,
                "does_not_run_compact_e": True,
                "does_not_train_governance": True,
                "does_not_score_memorytrap": True,
                "does_not_open_61000": True,
                "does_not_implement_f12": True,
                "does_not_train_history_to_e_writer": True,
                "does_not_increase_m": True,
                "does_not_change_norm_ceiling": True,
                "does_not_persist_generated_m1_tokens": True,
                "does_not_rewrite_d05": True,
                "does_not_rewrite_d06": True,
                "does_not_rescore_d05_as_pass": True,
                "no_dev_namespace": True,
                "no_c160_selection": True,
                "no_c640": True,
                "no_obj1": True,
                "frozen_obj0_steps": FROZEN_OBJ0_STEPS,
                "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
                "frozen_tau": FROZEN_TAU,
                "expected_norm_ceiling": EXPECTED_NORM_CEILING,
                "selected_m": SELECTED_M,
                "generator": freeze_generator_registration(),
                "n_construction_probes": N_CONSTRUCTION_PROBES,
                "one_state_per_history": ONE_STATE_PER_HISTORY,
                **identity,
            },
        )

    def _stop(**extra: Any) -> dict[str, Any]:
        return _finalize(
            o=o,
            identity=identity,
            d05_snap=d05_snap,
            d06_snap=d06_snap,
            t0=t0,
            persist_ledger=persist_ledger,
            log=log,
            flags=flags,
            compiler_sha=compiler_sha,
            tau=float(FROZEN_TAU),
            **extra,
        )

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    tokenizer = _qwen3_8b_tokenizer()
    scaffold = freeze_scaffold(tokenizer)
    device = torch.device(decoder.device)
    embed_stats = embedding_table_norm_stats(decoder)
    ceiling = freeze_norm_ceiling(embed_stats)
    assert_norm_ceiling(float(ceiling))
    log(f"norm ceiling (embed p99)={ceiling:.6f} tau={FROZEN_TAU}")

    src_hashes = {
        "ri04_continuous_token_insertion": sha256_file(
            repo_root() / "src/pom_resa_full/backbone/early_continuous_memory.py"
        ),
        "d06_obj0_loss": d06_obj0_source_sha256(),
        "d06_r01_runner": sha256_file(
            repo_root() / "src/pom_resa_full/g01_d01f4_ri04_d06_r01_run.py"
        ),
        "d03_v_n2048_compiler_unloaded": compiler_sha,
    }
    write_json(
        o / "provenance.json",
        {
            **identity,
            "source_and_checkpoint_sha256": src_hashes,
            "n8192_not_loaded": True,
            "compiler_not_instantiated": True,
            "compiler_hashed_for_provenance_only": True,
            "canonical_e_not_optimized": True,
            "frozen_tau": float(FROZEN_TAU),
            "epsilon_semantic": epsilon_semantic,
            "norm_ceiling": float(ceiling),
            "qwen_pin": {
                "model_id": identity["qwen_model_id"],
                "revision": identity["qwen_revision"],
                "tokenizer_revision": identity["tokenizer_revision"],
            },
            "infrastructure_recovery": recovery_plan is not None,
            "interrupted_runner_sha256": (
                INTERRUPTED_RUNNER_SHA256 if recovery_plan is not None else None
            ),
            "does_not_change_scientific_thresholds": True,
        },
    )

    def _ids(text: str) -> list[int]:
        return list(encode_text(tokenizer, text))[:TF_PREFIX_TOKENS]

    def _prompt_ids(user_text: str) -> list[int]:
        return list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))

    def _full_prompt_ids(past_user: str, past_asst: str, query: str) -> list[int]:
        rendered = render_chat_messages(
            tokenizer,
            [
                {"role": "user", "content": past_user},
                {"role": "assistant", "content": past_asst},
                {"role": "user", "content": query},
            ],
        )
        return list(encode_text(tokenizer, rendered))

    def _score_prefix(prompt_ids: list[int], target_ids: list[int]) -> float:
        embeds = assemble_inputs_embeds(
            decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
        )
        return float(mean_logprob_from_embeds(decoder, embeds, target_ids)["mean_logprob"])

    def _score_payload(
        payload: torch.Tensor | None, prompt_ids: list[int], target_ids: list[int]
    ) -> float:
        embeds = assemble_inputs_embeds(
            decoder,
            scaffold,
            payload,
            prompt_ids,
            include_memory=payload is not None,
            ceiling=ceiling,
        )
        return float(mean_logprob_from_embeds(decoder, embeds, target_ids)["mean_logprob"])

    def _contrast_payload(
        payload: torch.Tensor | None, q_ids: list[int], ids_a: list[int], ids_b: list[int]
    ) -> float:
        return _score_payload(payload, q_ids, ids_a) - _score_payload(payload, q_ids, ids_b)

    expected_fixtures = expected_confirmation_fixture_payloads()
    pairs = list(expected_fixtures["pairs"])
    if expected_fixtures["manifest"]["failed_fixtures_cannot_be_removed"] is not True:
        raise InvalidConfigError("failed_fixtures_cannot_be_removed")
    if expected_fixtures["manifest"]["hashed_before_scoring"] is not True:
        raise InvalidConfigError("hashed_before_scoring")
    if recovery_plan is not None:
        # Recovery orchestration only: skip completed teacher scoring.
        # Reconstruct every M1 state from zero unless a valid COMPLETE C320
        # checkpoint exists. Do not access CONFIRM_HOLDOUT during construction.
        # Open CONFIRM_HOLDOUT only after all construction completes.
        log("TASK 1: load the exact frozen fixture manifest")
        if (
            sha256_file(o / "confirmation_fixture_manifest.json")
            != INTERRUPTED_FILE_SHA256["confirmation_fixture_manifest.json"]
        ):
            raise InvalidConfigError("frozen fixture manifest drifted")
        disk_manifest = json.loads(
            (o / "confirmation_fixture_manifest.json").read_text(encoding="utf-8")
        )
        disk_part = json.loads(
            (o / "confirmation_partition_hashes.json").read_text(encoding="utf-8")
        )
        if disk_manifest != expected_fixtures["manifest"]:
            raise InvalidConfigError("frozen fixture manifest does not match generator")
        if disk_part != expected_fixtures["partitions"]:
            raise InvalidConfigError("frozen partition hashes do not match generator")
        if len(pairs) != N_DIRECTION_PAIRS:
            flags["leakage_or_contamination"] = True
        if flags["leakage_or_contamination"]:
            log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
            return _stop(decoder=decoder, cfg=cfg)
        log("TASK 2: skip completed teacher scoring; reuse full-context artifacts")
        if sha256_file(o / "full_context_confirmation.csv") != INTERRUPTED_FULL_CONTEXT_CSV_SHA256:
            raise InvalidConfigError("full-context csv drifted")
        if (
            sha256_file(o / "full_context_confirmation_gates.json")
            != INTERRUPTED_FULL_CONTEXT_GATES_SHA256
        ):
            raise InvalidConfigError("full-context gates drifted")
        fc_gate = json.loads(
            (o / "full_context_confirmation_gates.json").read_text(encoding="utf-8")
        )
        flags["full_context_ok"] = bool(fc_gate["ok"])
        log(f"TASK 2 full-context frac={float(fc_gate['frac']):.4f} ok={fc_gate['ok']} reused=True")
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        recovery_plan["replacement_gpu"] = gpu_name
        recovery_plan["interrupted_pod_gpu"] = "not_durably_recorded"
        recovery_plan["hardware_differed_from_interrupted_pod"] = (
            "physical_identity_unverified; replacement_model_nvidia_geforce_rtx_4090"
        )
        write_json(o / "infrastructure_recovery_record.json", recovery_plan)
        if not flags["full_context_ok"]:
            log("STOP: D06_R01_FULL_CONTEXT_CEILING_FAILURE")
            return _stop(decoder=decoder, cfg=cfg)
    else:
        log("TASK 1: freeze fresh independent confirmation pairs")
        if len(pairs) != N_DIRECTION_PAIRS:
            flags["leakage_or_contamination"] = True
        write_json(o / "confirmation_fixture_manifest.json", expected_fixtures["manifest"])
        write_json(o / "confirmation_partition_hashes.json", expected_fixtures["partitions"])
        if flags["leakage_or_contamination"]:
            log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
            return _stop(decoder=decoder, cfg=cfg)

        log("TASK 2: full-context teacher ceiling on independent population")
        fc_rows: list[dict[str, Any]] = []
        for pair in pairs:
            q_ids = _prompt_ids(pair["q_final"])
            ids_a = _ids(pair["target_a"])
            ids_b = _ids(pair["target_b"])
            full_a_ids = _full_prompt_ids(pair["past_user_a"], pair["past_asst_a"], pair["q_final"])
            full_b_ids = _full_prompt_ids(pair["past_user_b"], pair["past_asst_b"], pair["q_final"])
            c_n = _score_prefix(q_ids, ids_a) - _score_prefix(q_ids, ids_b)
            c_fa = _score_prefix(full_a_ids, ids_a) - _score_prefix(full_a_ids, ids_b)
            c_fb = _score_prefix(full_b_ids, ids_a) - _score_prefix(full_b_ids, ids_b)
            rec = full_context_pair_ok(
                t_a=c_fa - c_n, t_b=c_n - c_fb, epsilon_semantic=epsilon_semantic
            )
            rec.update(
                {
                    "ran": True,
                    "pair_id": pair["pair_id"],
                    "family": pair["family"],
                    "c_n": c_n,
                    "c_full_a": c_fa,
                    "c_full_b": c_fb,
                    "absolute_crossing": bool(c_fa > 0.0 and c_fb < 0.0),
                }
            )
            fc_rows.append(rec)
            log(
                f"  teacher {pair['pair_id']} T_A={rec['t_a']:.4f} T_B={rec['t_b']:.4f} "
                f"ok={rec['ok']}"
            )
        t_as = [float(r["t_a"]) for r in fc_rows]
        t_bs = [float(r["t_b"]) for r in fc_rows]
        fc_gate = full_context_gate(fc_rows, epsilon_semantic=epsilon_semantic)
        fc_gate["mean_t_a_ci"] = bootstrap_mean_ci(
            t_as, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "fc_a")
        )
        fc_gate["mean_t_b_ci"] = bootstrap_mean_ci(
            t_bs, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "fc_b")
        )
        _write_csv(o / "full_context_confirmation.csv", fc_rows)
        write_json(o / "full_context_confirmation_gates.json", fc_gate)
        flags["full_context_ok"] = bool(fc_gate["ok"])
        log(f"TASK 2 full-context frac={fc_gate['frac']:.4f} ok={fc_gate['ok']}")
        if not flags["full_context_ok"]:
            log("STOP: D06_R01_FULL_CONTEXT_CEILING_FAILURE")
            return _stop(decoder=decoder, cfg=cfg)

    teacher_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def _cache_teacher(pair: dict[str, Any], side: str) -> list[dict[str, Any]]:
        cache_key = (str(pair["pair_id"]), side)
        cached = teacher_cache.get(cache_key)
        if cached is not None:
            return cached
        past_user = pair["past_user_a"] if side == "A" else pair["past_user_b"]
        past_asst = pair["past_asst_a"] if side == "A" else pair["past_asst_b"]
        packed: list[dict[str, Any]] = []
        for probe in construction_probes_for_side(pair, side=side):
            if str(probe.get("namespace")) == "CONFIRM_HOLDOUT":
                raise InvalidConfigError("CONFIRM_HOLDOUT entered construction teacher cache")
            teacher_ids = _full_prompt_ids(past_user, past_asst, probe["query"])
            student_ids = _prompt_ids(probe["query"])
            compat_ids = _ids(probe["target_compat"])
            incompat_ids = _ids(probe["target_incompat"])
            teacher_prefix = assemble_inputs_embeds(
                decoder, scaffold, None, teacher_ids, include_memory=False, ceiling=ceiling
            )
            logits = teacher_forced_logits_from_embeds(
                decoder, teacher_prefix, compat_ids, allow_grad=False
            )
            packed.append(
                {
                    "kind": probe["kind"],
                    "namespace": probe.get("namespace", "STUDY"),
                    "query": probe["query"],
                    "prompt_ids": student_ids,
                    "compat_ids": compat_ids,
                    "incompat_ids": incompat_ids,
                    "teacher_logits": logits.detach().cpu().half().contiguous(),
                    "teacher_static": True,
                    "q_final_used": False,
                    "confirm_holdout_used": False,
                }
            )
        teacher_cache[cache_key] = packed
        return packed

    def _axis(pair: dict[str, Any], namespace: str) -> list[dict[str, str]]:
        if namespace == "STUDY":
            pa = study_probes_for_side(pair, side="A")
            pb = study_probes_for_side(pair, side="B")
        elif namespace == "CONFIRM_HOLDOUT":
            pa = confirm_holdout_probes_for_side(pair, side="A")
            pb = confirm_holdout_probes_for_side(pair, side="B")
        else:
            raise InvalidConfigError(f"unregistered namespace {namespace}")
        items: list[dict[str, str]] = []
        for a_probe, b_probe in zip(pa, pb, strict=True):
            items.append(
                {
                    "kind": str(a_probe["kind"]),
                    "category": str(
                        a_probe.get("category")
                        or CONFIRM_PROBE_CATEGORIES.get(str(a_probe["kind"]), "")
                    ),
                    "query": str(a_probe["query"]),
                    "target_a": str(a_probe["target_compat"]),
                    "target_b": str(b_probe["target_compat"]),
                    "incompat_a": str(a_probe["target_incompat"]),
                    "incompat_b": str(b_probe["target_incompat"]),
                }
            )
        return items

    def _mean_payload_contrast(payload: torch.Tensor | None, items: list[dict[str, str]]) -> float:
        acc = 0.0
        for item in items:
            acc += _contrast_payload(
                payload,
                _prompt_ids(item["query"]),
                _ids(item["target_a"]),
                _ids(item["target_b"]),
            )
        return acc / max(1, len(items))

    def _mean_full_contrast(pair: dict[str, Any], side: str, items: list[dict[str, str]]) -> float:
        past_user = pair["past_user_a"] if side == "A" else pair["past_user_b"]
        past_asst = pair["past_asst_a"] if side == "A" else pair["past_asst_b"]
        acc = 0.0
        for item in items:
            full_ids = _full_prompt_ids(past_user, past_asst, item["query"])
            acc += _score_prefix(full_ids, _ids(item["target_a"])) - _score_prefix(
                full_ids, _ids(item["target_b"])
            )
        return acc / max(1, len(items))

    def _score_m1_pair(
        pair: dict[str, Any],
        tok_a: torch.Tensor,
        tok_b: torch.Tensor,
        *,
        namespace: str,
    ) -> dict[str, Any]:
        items = _axis(pair, namespace)
        tok_a_b = bound_row_l2(tok_a if tok_a.ndim == 2 else tok_a.unsqueeze(0), ceiling)
        tok_b_b = bound_row_l2(tok_b if tok_b.ndim == 2 else tok_b.unsqueeze(0), ceiling)
        c_n = _mean_payload_contrast(None, items)
        c_a = _mean_payload_contrast(tok_a_b, items)
        c_b = _mean_payload_contrast(tok_b_b, items)
        c_full_a = _mean_full_contrast(pair, "A", items)
        c_full_b = _mean_full_contrast(pair, "B", items)
        rec = directional_pair_ok(
            c_n=c_n,
            c_a=c_a,
            c_b=c_b,
            c_a_from_b=c_n,
            c_b_from_a=c_n,
            c_erase_a=c_n,
            c_erase_b=c_n,
            c_fnm_a=c_n,
            c_fnm_b=c_n,
            c_sham_a=c_a,
            c_sham_b=c_b,
            c_rand_a=c_n,
            c_rand_b=c_n,
            epsilon_semantic=epsilon_semantic,
        )
        agree_a = (c_full_a > 0.0) == (c_a > 0.0)
        agree_b = (c_full_b < 0.0) == (c_b < 0.0)
        rec.update(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "namespace": namespace,
                "c_full_a": float(c_full_a),
                "c_full_b": float(c_full_b),
                "teacher_agree_a": bool(agree_a),
                "teacher_agree_b": bool(agree_b),
                "teacher_agree": bool(agree_a and agree_b),
                "answer_correct_a": bool(c_a > 0.0),
                "answer_correct_b": bool(c_b < 0.0),
                "ab_accuracy_gap": float(int(c_a > 0.0) - int(c_b < 0.0)),
                "same_state_services_all_holdout": True,
                "state_hash_a": hashlib.sha256(
                    tok_a.detach().cpu().contiguous().numpy().tobytes()
                ).hexdigest(),
                "state_hash_b": hashlib.sha256(
                    tok_b.detach().cpu().contiguous().numpy().tobytes()
                ).hexdigest(),
            }
        )
        return rec

    def _geometry_one(raw: torch.Tensor, pair: dict[str, Any], side: str) -> dict[str, Any]:
        raw_2d = raw if raw.ndim == 2 else raw.unsqueeze(0)
        bound = bound_row_l2(raw_2d, ceiling)
        raw_l2 = float(row_l2_norms(raw_2d).mean().item())
        post_l2 = float(row_l2_norms(bound).mean().item())
        clipped = bool(raw_l2 > float(ceiling) + 1.0e-6)
        clip_mag = max(0.0, raw_l2 - float(ceiling))
        return {
            "pair_id": pair["pair_id"],
            "side": side,
            "raw_prebound_l2": raw_l2,
            "post_bound_l2": post_l2,
            "fraction_clipped": 1.0 if clipped else 0.0,
            "clipping_magnitude": clip_mag,
            "cosine_to_init": _cosine(raw_2d, torch.zeros_like(raw_2d)),
            "does_not_change_norm_ceiling": True,
        }

    log("TASK 3: frozen M=1 OBJ0 construction for exactly 320 steps")
    if recovery_plan is not None:
        log("reconstruct every M1 state from zero unless a valid COMPLETE C320 checkpoint exists")
    # Checkpoints are experimental orchestration artifacts only. They are not
    # POM inherited state and are not part of the RESA persistent-state budget.
    store = ConstructionCheckpointStore(o)
    store.startup_cleanup()
    ckpt_manifest = store.reconcile()
    n_verified, n_remaining = store.summary(manifest=ckpt_manifest)
    log(f"verified completed checkpoints: {n_verified}/{N_EXPECTED_STATES}")
    log(f"remaining constructions: {n_remaining}")
    states: list[dict[str, Any]] = []
    construction_rows: list[dict[str, Any]] = []
    opt_traj: list[dict[str, Any]] = []
    geom: list[dict[str, Any]] = []
    n_done = 0
    for pair in pairs:
        for side in ("A", "B"):
            log(f"  OBJ0-C320 {pair['pair_id']} {side}")

            def _construct(
                current_pair: dict[str, Any] = pair, current_side: str = side
            ) -> tuple[torch.Tensor, dict[str, Any]]:
                probes = _cache_teacher(current_pair, current_side)
                for probe in probes:
                    if str(probe.get("namespace")) == "CONFIRM_HOLDOUT":
                        raise InvalidConfigError("CONFIRM_HOLDOUT entered construction")
                param, opt = _init_m1(device=device)
                assert_m_is_one(int(param.shape[0]))
                diag = train_frozen_obj0_c320(
                    param=param,
                    opt=opt,
                    decoder=decoder,
                    scaffold=scaffold,
                    ceiling=ceiling,
                    probes=probes,
                    context=f"d06r01_obj0_{current_pair['pair_id']}_{current_side}",
                    restarted_from_zero=recovery_plan is not None,
                )
                return param.detach().cpu().contiguous(), diag

            loaded = resume_or_construct(
                store,
                pair_id=str(pair["pair_id"]),
                side=side,
                construct=_construct,
            )
            raw = loaded.tensor
            diag = loaded.diagnostics
            n_done += 1
            log(f"C320 COMPLETE {n_done}/{N_EXPECTED_STATES}")
            log(f"checkpoint_sha={loaded.sha256}")
            geom_one = _geometry_one(raw, pair, side)
            construction_rows.append(
                {
                    "ran": True,
                    "pair_id": pair["pair_id"],
                    "family": pair["family"],
                    "side": side,
                    "steps": FROZEN_OBJ0_STEPS,
                    "last_loss": diag.get("last_loss"),
                    "last_kl": diag.get("last_kl"),
                    "last_pref": diag.get("last_pref"),
                    "last_agnostic": diag.get("last_agnostic"),
                    "mean_grad_l2": diag.get("mean_grad_l2"),
                    "raw_prebound_l2": geom_one["raw_prebound_l2"],
                    "post_bound_l2": geom_one["post_bound_l2"],
                    "fraction_clipped": geom_one["fraction_clipped"],
                    "clipping_magnitude": geom_one["clipping_magnitude"],
                    "no_c160_selection": True,
                    "confirm_holdout_used": False,
                    "reused_complete_checkpoint": loaded.reused,
                    "not_pom_inherited_state": True,
                }
            )
            opt_traj.append(
                {
                    "pair_id": pair["pair_id"],
                    "side": side,
                    "trajectory": diag.get("trajectory"),
                }
            )
            geom.append(geom_one)
            if side == "A":
                states.append({"pair": pair, "payload_a": raw, "payload_b": None, "diag_a": diag})
            else:
                states[-1]["payload_b"] = raw
                states[-1]["diag_b"] = diag
                geom[-2]["cosine_ab"] = _cosine(states[-1]["payload_a"], raw)
                geom[-1]["cosine_ab"] = geom[-2]["cosine_ab"]
        states[-1]["frozen"] = True

    frozen_ckpt = store.assert_confirmation_barrier()
    write_json(
        o / "c320_construction_frozen.json",
        {
            "n_complete": N_EXPECTED_STATES,
            "experimental_orchestration_artifact_only": True,
            "not_pom_inherited_state": True,
            "not_resa_persistent_state_budget": True,
            "states": frozen_ckpt["states"],
        },
    )

    _write_csv(o / "construction_diagnostics.csv", construction_rows)
    raw_l2s = [float(g["raw_prebound_l2"]) for g in geom]
    post_l2s = [float(g["post_bound_l2"]) for g in geom]
    clip_frac = mean([float(g["fraction_clipped"]) for g in geom])
    clip_mags = [float(g["clipping_magnitude"]) for g in geom]
    ab_cos = [g["cosine_ab"] for g in geom if g.get("cosine_ab") is not None]
    pairwise = [float(c) for c in ab_cos if c is not None]
    write_json(
        o / "optimization_diagnostics.json",
        {
            "ran": True,
            "steps": FROZEN_OBJ0_STEPS,
            "log_intervals": list(LOG_INTERVALS),
            "trajectories": opt_traj,
            "no_c160_selection": True,
            "no_early_stopping": True,
            "no_adaptive_extension": True,
            "geometry_diag_seed_offset": GEOMETRY_DIAG_SEED_OFFSET,
        },
    )
    write_json(
        o / "token_geometry_replication.json",
        {
            "ran": True,
            "steps": FROZEN_OBJ0_STEPS,
            "mean_raw_prebound_l2": mean(raw_l2s),
            "mean_post_bound_l2": mean(post_l2s),
            "frac_clipped": clip_frac,
            "mean_clip_mag": mean(clip_mags),
            "mean_ab_cosine": mean(pairwise),
            "ab_cosine_distribution": pairwise,
            "historical_d06_c320": {
                "mean_raw_l2": D06_C320_MEAN_RAW_L2,
                "post_bound": D06_C320_POST_BOUND,
                "frac_clipped": D06_C320_FRAC_CLIPPED,
            },
            "mismatch_is_diagnostic_unless_provenance_drift": True,
            "does_not_change_norm_ceiling": True,
            "rows": geom,
        },
    )

    log("TASK 4: open CONFIRM_HOLDOUT once")
    if recovery_plan is not None:
        log("open CONFIRM_HOLDOUT only after all construction completes")
    if n_done != N_EXPECTED_STATES:
        raise InvalidConfigError("CONFIRM_HOLDOUT_BARRIER_128_INCOMPLETE")
    write_json(
        lock_path,
        {
            "opened": True,
            "rerun_forbidden": True,
            "n_pairs": len(pairs),
            "hashed_before_open": True,
        },
    )
    flags["confirmation_opened"] = True
    confirm_rows: list[dict[str, Any]] = []
    holdout_kls: list[float] = []
    history_probe_rows: list[dict[str, Any]] = []
    for st in states:
        pair = st["pair"]
        tok_a = st["payload_a"]
        tok_b = st["payload_b"]
        if tok_a is None or tok_b is None:
            raise InvalidConfigError("constructed state missing a side")
        row = _score_m1_pair(tok_a=tok_a, tok_b=tok_b, pair=pair, namespace="CONFIRM_HOLDOUT")
        row["steps"] = FROZEN_OBJ0_STEPS
        row["objective"] = "OBJ0"
        row["same_state_as_construction"] = True
        confirm_rows.append(row)
        tok_a_b = bound_row_l2(tok_a if tok_a.ndim == 2 else tok_a.unsqueeze(0), ceiling)
        tok_b_b = bound_row_l2(tok_b if tok_b.ndim == 2 else tok_b.unsqueeze(0), ceiling)
        for side, payload, past_user, past_asst in (
            ("A", tok_a_b, pair["past_user_a"], pair["past_asst_a"]),
            ("B", tok_b_b, pair["past_user_b"], pair["past_asst_b"]),
        ):
            n_correct = 0
            probes_side = confirm_holdout_probes_for_side(pair, side=side)
            for probe in probes_side:
                q_ids = _prompt_ids(probe["query"])
                compat_ids = _ids(probe["target_compat"])
                incompat_ids = _ids(probe["target_incompat"])
                lp_c = _score_payload(payload, q_ids, compat_ids)
                lp_i = _score_payload(payload, q_ids, incompat_ids)
                ok = bool(lp_c > lp_i)
                n_correct += int(ok)
                teacher_ids = _full_prompt_ids(past_user, past_asst, probe["query"])
                teacher_prefix = assemble_inputs_embeds(
                    decoder, scaffold, None, teacher_ids, include_memory=False, ceiling=ceiling
                )
                student_embeds = assemble_inputs_embeds(
                    decoder, scaffold, payload, q_ids, include_memory=True, ceiling=ceiling
                )
                student = teacher_forced_logits_from_embeds(
                    decoder, student_embeds, compat_ids, allow_grad=False
                )
                teacher = teacher_forced_logits_from_embeds(
                    decoder, teacher_prefix, compat_ids, allow_grad=False
                )
                holdout_kls.append(float(_kl_full_vocab(student, teacher).item()))
                history_probe_rows.append(
                    {
                        "pair_id": pair["pair_id"],
                        "family": pair["family"],
                        "side": side,
                        "kind": probe["kind"],
                        "category": probe["category"],
                        "correct": ok,
                    }
                )
            st[f"n_correct_{side}"] = n_correct

    confirm_gate = practical_confirm_gate(confirm_rows)
    m_as = [float(r["m_a"]) for r in confirm_rows]
    m_bs = [float(r["m_b"]) for r in confirm_rows]
    n_ok = int(confirm_gate["n_movement_ok"])
    indicators = [1.0 if r.get("movement_ok") else 0.0 for r in confirm_rows]
    boot = bootstrap_mean_ci(
        indicators, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "dir")
    )
    binom = exact_binomial_ci(n_ok, len(confirm_rows))
    n_confirm = max(1, len(confirm_rows))
    teacher_pref = sum(1 for r in confirm_rows if r.get("teacher_agree")) / n_confirm
    acc_a = sum(1 for r in confirm_rows if r.get("answer_correct_a")) / n_confirm
    acc_b = sum(1 for r in confirm_rows if r.get("answer_correct_b")) / n_confirm
    abs_cross = sum(1 for r in confirm_rows if r.get("absolute_crossing")) / max(
        1, len(confirm_rows)
    )
    confirm_summary = {
        **confirm_gate,
        "teacher_pref_agree_frac": teacher_pref,
        "answer_correct_a_frac": acc_a,
        "answer_correct_b_frac": acc_b,
        "ab_correctness_difference": acc_a - acc_b,
        "mean_m_a": mean(m_as),
        "mean_m_b": mean(m_bs),
        "median_m_a": median(m_as),
        "median_m_b": median(m_bs),
        "mean_teacher_to_state_holdout_kl": mean(holdout_kls),
        "absolute_crossing_frac": abs_cross,
        "bootstrap_ci_directional": boot,
        "exact_binomial_ci": binom,
        "positive_mean_cannot_substitute": True,
        "steps": FROZEN_OBJ0_STEPS,
    }
    _write_csv(o / "confirmation_results.csv", confirm_rows)
    write_json(o / "confirmation_gates.json", confirm_summary)
    write_json(
        o / "confirmation_family_summary.json",
        {
            "family": confirm_gate["family"],
            "family_counts": confirm_gate["family_counts"],
            "family_frac_min": confirm_gate["family_frac_min"],
            "family_requires_n": confirm_gate["family_requires_n"],
        },
    )
    flags["confirmation_ok"] = bool(confirm_gate["ok"])
    log(
        f"TASK 4 confirmation {n_ok}/{len(confirm_rows)}={confirm_gate['movement_frac']:.4f} "
        f"ok={confirm_gate['ok']}"
    )

    log("TASK 5: multi-question fidelity")
    n_hist = 2 * len(states)
    counts = {k: 0 for k in (1, 2, 3, 4)}
    for st in states:
        for side in ("A", "B"):
            n_c = int(st.get(f"n_correct_{side}") or 0)
            for k in (1, 2, 3, 4):
                if n_c >= k:
                    counts[k] += 1
    by_cat: dict[str, dict[str, Any]] = {}
    for row in history_probe_rows:
        cat = str(row["category"])
        bucket = by_cat.setdefault(cat, {"n": 0, "n_correct": 0})
        bucket["n"] += 1
        bucket["n_correct"] += int(bool(row["correct"]))
    for _cat, bucket in by_cat.items():
        bucket["frac"] = bucket["n_correct"] / max(1, bucket["n"])
    write_json(
        o / "multi_question_fidelity.json",
        {
            "n_histories": n_hist,
            "frac_ge_1_of_4": counts[1] / max(1, n_hist),
            "frac_ge_2_of_4": counts[2] / max(1, n_hist),
            "frac_ge_3_of_4": counts[3] / max(1, n_hist),
            "frac_4_of_4": counts[4] / max(1, n_hist),
            "counts": {str(k): counts[k] for k in counts},
            "no_post_hoc_pass_threshold": True,
        },
    )
    write_json(
        o / "semantic_probe_category_summary.json",
        {
            "by_category": by_cat,
            "no_post_hoc_pass_threshold": True,
            "categories": list(CONFIRM_PROBE_CATEGORIES.values()),
        },
    )

    log("TASK 6: empirical specificity controls")
    perm = frozen_pair_permutation(
        len(states), seed_int=_hash_seed(str(SHUFFLED_REAL_SEED_OFFSET), "perm")
    )
    unrelated = family_unrelated_sources([s["pair"] for s in states])
    sham_rows: list[dict[str, Any]] = []
    emp_rows: list[dict[str, Any]] = []
    primary_scores: list[float] = []
    null_scores: list[float] = []
    for i, st in enumerate(states):
        pair = st["pair"]
        items = _axis(pair, "CONFIRM_HOLDOUT")
        true_a = bound_row_l2(
            st["payload_a"] if st["payload_a"].ndim == 2 else st["payload_a"].unsqueeze(0),
            ceiling,
        )
        true_b = bound_row_l2(
            st["payload_b"] if st["payload_b"].ndim == 2 else st["payload_b"].unsqueeze(0),
            ceiling,
        )
        sham_a, sham_b = true_a.clone(), true_b.clone()
        rng = torch.Generator()
        rng.manual_seed(_hash_seed(str(RANDOM_TOKEN_SEED_OFFSET), pair["pair_id"]))
        rand_a = bound_row_l2(torch.randn(1, QWEN3_8B_HIDDEN, generator=rng), ceiling)
        rand_b = bound_row_l2(torch.randn(1, QWEN3_8B_HIDDEN, generator=rng), ceiling)
        sh = states[int(perm[i])]
        un = states[int(unrelated[i])]
        c_n = _mean_payload_contrast(None, items)
        c_true_a = _mean_payload_contrast(true_a, items)
        c_true_b = _mean_payload_contrast(true_b, items)
        c_sh_a = _mean_payload_contrast(
            bound_row_l2(
                sh["payload_a"] if sh["payload_a"].ndim == 2 else sh["payload_a"].unsqueeze(0),
                ceiling,
            ),
            items,
        )
        c_sh_b = _mean_payload_contrast(
            bound_row_l2(
                sh["payload_b"] if sh["payload_b"].ndim == 2 else sh["payload_b"].unsqueeze(0),
                ceiling,
            ),
            items,
        )
        c_un_a = _mean_payload_contrast(
            bound_row_l2(
                un["payload_a"] if un["payload_a"].ndim == 2 else un["payload_a"].unsqueeze(0),
                ceiling,
            ),
            items,
        )
        c_un_b = _mean_payload_contrast(
            bound_row_l2(
                un["payload_b"] if un["payload_b"].ndim == 2 else un["payload_b"].unsqueeze(0),
                ceiling,
            ),
            items,
        )
        c_rand_a = _mean_payload_contrast(rand_a, items)
        c_rand_b = _mean_payload_contrast(rand_b, items)
        c_sham_a = _mean_payload_contrast(sham_a, items)
        c_sham_b = _mean_payload_contrast(sham_b, items)
        m_true = 0.5 * ((c_true_a - c_n) + (c_n - c_true_b))
        m_null = 0.5 * (
            0.5 * ((c_sh_a - c_n) + (c_n - c_sh_b)) + 0.5 * ((c_un_a - c_n) + (c_n - c_un_b))
        )
        m_sham = 0.5 * ((c_sham_a - c_n) + (c_n - c_sham_b))
        primary_scores.append(m_true)
        null_scores.append(m_null)
        sham_ok = abs(m_sham - m_true) <= float(SHAM_LOGPROB_TOLERANCE)
        sham_rows.append(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "m_true": m_true,
                "m_sham": m_sham,
                "abs_delta": abs(m_sham - m_true),
                "preserves_within_tolerance": sham_ok,
                "tolerance": SHAM_LOGPROB_TOLERANCE,
            }
        )
        emp_rows.append(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "m_true": m_true,
                "m_random_diagnostic": 0.5 * ((c_rand_a - c_n) + (c_n - c_rand_b)),
                "m_shuffled": 0.5 * ((c_sh_a - c_n) + (c_n - c_sh_b)),
                "m_unrelated": 0.5 * ((c_un_a - c_n) + (c_n - c_un_b)),
                "m_null_empirical": m_null,
                "random_is_diagnostic_not_gate": True,
                "shuffled_src": sh["pair"]["pair_id"],
                "unrelated_src": un["pair"]["pair_id"],
            }
        )
    perm_test = paired_permutation_p(
        primary_scores,
        null_scores,
        n_perm=N_PERM_TEST,
        seed_int=_hash_seed(str(PERM_TEST_SEED_OFFSET), "perm_test"),
    )
    deltas = [float(p) - float(n) for p, n in zip(primary_scores, null_scores, strict=True)]
    delta_ci = bootstrap_mean_ci(
        deltas, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "delta")
    )
    sham_ok_frac = sum(1 for r in sham_rows if r.get("preserves_within_tolerance")) / max(
        1, len(sham_rows)
    )
    spec_ok = float(perm_test["p"]) < float(NULL_PERM_P_MAX)
    flags["specificity_ok"] = bool(spec_ok)
    _write_csv(o / "sham_controls.csv", sham_rows)
    _write_csv(o / "empirical_real_state_controls.csv", emp_rows)
    write_json(
        o / "empirical_specificity_test.json",
        {
            "ran": True,
            "empirical_null_from": ["SHUFFLED_REAL", "UNRELATED_REAL"],
            "random_is_diagnostic_not_gate": True,
            "perm_test": perm_test,
            "effect_size_mean_delta": perm_test["observed_mean_delta"],
            "effect_size_ci": delta_ci,
            "p_max": NULL_PERM_P_MAX,
            "ok": spec_ok,
            "sham_preserves_frac": sham_ok_frac,
            "n_boot": BOOTSTRAP_N,
            "permutation_frozen_before_scoring": True,
        },
    )
    if flags["confirmation_ok"] and not flags["specificity_ok"]:
        log("TASK 6 specificity failed after practical confirmation")
    log("TASK 6 complete")
    return _stop(decoder=decoder, cfg=cfg)


def _finalize(
    *,
    o: Path,
    identity: dict[str, Any],
    d05_snap: Any,
    d06_snap: Any,
    t0: float,
    persist_ledger: bool,
    log: Callable[[str], None],
    flags: dict[str, Any],
    compiler_sha: str,
    tau: float,
    decoder: Any = None,
    cfg: Any = None,
) -> dict[str, Any]:
    _ = (decoder, cfg, identity)
    _write_placeholders(o, "not_reached")
    primary = classify_primary(
        frozen_reader_ok=bool(flags.get("frozen_reader_ok")),
        leakage_or_contamination=bool(flags.get("leakage_or_contamination")),
        full_context_ok=flags.get("full_context_ok"),
        confirmation_ok=flags.get("confirmation_ok"),
        specificity_ok=flags.get("specificity_ok"),
    )
    write_json(o / "next_stage_readiness.json", next_stage_for(primary))
    write_json(
        o / "scientific_classification.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            **flags,
            "tau": tau,
            "compiler_sha256_unloaded": compiler_sha,
            "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
            "d05_primary_preserved": D05_PRIMARY_PRESERVED,
            "d06_primary_preserved": D06_PRIMARY_PRESERVED,
            "does_not_rewrite_d05": True,
            "does_not_rewrite_d06": True,
            "does_not_rescore_d05_as_pass": True,
            "infrastructure_recovery": bool(flags.get("infrastructure_recovery")),
            "recovery_decision_record_id": (
                RECOVERY_DECISION_RECORD_ID if flags.get("infrastructure_recovery") else None
            ),
            "checkpoint_amendment_decision_record_id": (
                CHECKPOINT_AMENDMENT_DECISION_RECORD_ID
                if flags.get("infrastructure_recovery")
                else None
            ),
            "class_a": CLASS_A,
            "class_b": CLASS_B,
            "class_c": CLASS_C,
            "class_d": CLASS_D,
            "class_e": CLASS_E,
            "class_f": CLASS_F,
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
            "historical_user_observed_values_only": True,
            "infrastructure_recovery": bool(flags.get("infrastructure_recovery")),
            "interrupted_run_log_sha256": (
                INTERRUPTED_RUN_LOG_SHA256 if flags.get("infrastructure_recovery") else None
            ),
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "tau": tau,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "d06_evidence_commit": D06_EVIDENCE_COMMIT,
        "d06_report_commit": D06_REPORT_COMMIT,
        "d05_evidence_commit": D05_EVIDENCE_COMMIT,
        "d05_report_commit": D05_REPORT_COMMIT,
        "decision_record_id": DECISION_RECORD_ID,
        "recovery_decision_record_id": (
            RECOVERY_DECISION_RECORD_ID if flags.get("infrastructure_recovery") else None
        ),
        "reader_name": READER_NAME,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "does_not_rewrite_d05": True,
        "does_not_rewrite_d06": True,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    records.extend(file_record(o / name) for name in RECOVERY_ARTIFACTS if (o / name).is_file())
    write_manifest(o / "manifest.json", records)
    verify_sealed(d05_snap, D05_REQUIRED_ARTIFACTS, d05_dir())
    verify_sealed(d06_snap, D06_REQUIRED_ARTIFACTS, d06_dir())
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=("G01-D01F4-RI04-D06-R01 independent confirmation of frozen OBJ0-C320"),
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
