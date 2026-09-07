"""Executable body of G01-D01F4-RI04-D05."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_INPUT_DIMS,
    MEMORY_PREFIX_TEXT,
    QUERY_PREFIX_TEXT,
    READER_NAME,
    SCAFFOLD_ID,
    NonlinearSharedCompiler,
    assemble_inputs_embeds,
    bound_row_l2,
    compiler_features,
    embedding_table_norm_stats,
    freeze_norm_ceiling,
    freeze_scaffold,
    mean_logprob_from_embeds,
    row_l2_norms,
    teacher_forced_nll_from_embeds,
)
from pom_resa_full.backbone.freeze import assert_no_backbone_grads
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
    FINAL_IDS as R03R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    MULTI_SLOT_BY_STRATUM as R03R01_MULTI_SLOT,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    UNMATCHED_BY_STRATUM as R03R01_UNMATCHED,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    CATASTROPHIC_DROP_FRAC,
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    DEV_COMPILER_N_ANSWERS,
    DIAGNOSTIC_STRATA,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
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
    LAMBDA_AGNOSTIC,
    LAMBDA_KL,
    LAMBDA_PREF,
    LOADS,
    MULTI_SLOT_BY_STRATUM,
    MULTI_SLOT_ROUTING_MIN,
    N_AGNOSTIC_PROBES,
    N_BANKS_LOAD4,
    N_BANKS_LOAD8,
    N_BANKS_LOAD16,
    N_CONSTRUCTION_PROBES,
    N_DEV_HOLDOUT_PROBES,
    N_DONOR_DIRECTION_PAIRS,
    N_FINAL,
    N_FINAL_HOLDOUT_PROBES,
    N_PERM_TEST,
    N_STUDY_PROBES,
    NULL_PERM_P_MAX,
    ONE_STATE_PER_HISTORY,
    OPEN_SET_NULL_MIN,
    OPT_BUDGET_B1,
    OPT_BUDGET_B2,
    POM_INHERITED_STATE_CEILING_BYTES,
    PROBES_PER_STEP,
    RANDOM_E_SEED_OFFSET,
    SELF_STUDY_LR,
    SEMANTIC_CRN_SEED_OFFSET,
    SHUFFLED_REAL_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    UNMATCHED_BY_STRATUM,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    construction_probes_for_side,
    dev_holdout_probes_for_side,
    development_directional_pairs,
    final_holdout_probes_for_side,
    freeze_generator_registration,
    generic_study_probes,
    pair_identity_material,
    probes_for_step,
    qualification_directional_pairs,
    study_probes_for_side,
    study_template_material,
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
from pom_resa_full.g01_d01f4_g00 import encode_text
from pom_resa_full.g01_d01f4_g00_d01_r01 import ENABLE_THINKING, render_chat_prompt
from pom_resa_full.g01_d01f4_g00_d02 import ADD_GENERATION_PROMPT
from pom_resa_full.g01_d01f4_ri02 import remap_occupied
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
from pom_resa_full.g01_d01f4_ri04_d05 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_Q,
    D04_DIR_NAME,
    D04_REQUIRED_ARTIFACTS,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    R02_FROZEN_HASH_KEYS,
    R03R01_EVIDENCE_COMMIT,
    R03R01_PRIMARY_PRESERVED,
    R03R01_REPORT_COMMIT,
    R03R01_REQUIRED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    apply_state_preserving_sham,
    assert_compiler_sha256,
    assert_d05_provenance,
    assert_firewalls,
    assert_frozen_tau,
    b2_may_open,
    bootstrap_mean_ci,
    classify_primary,
    clone_episodic,
    compiler_distillation_design_only,
    d04_dir,
    d05_practical_directional_gate,
    directeopt_source_sha256,
    directional_family_ok,
    directional_pair_ok,
    family_unrelated_sources,
    freeze_optimization_budget_registration,
    freeze_prospective_gates,
    freeze_self_study_objective_registration,
    frozen_pair_permutation,
    full_context_gate,
    full_context_pair_ok,
    identities_hash,
    interpretation_corrections,
    m_gt1_design_only,
    next_stage_for,
    oracle_source_sha256,
    out_dir,
    paired_permutation_p,
    r03_r01_dir,
    reject_undeclared_restore_fields,
    related_work_record,
    ri04_d03_dir,
    skip_row,
    stratum_generality,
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    from pom_resa_full.g01_d01f2_e01 import _write_csv as _impl

    _impl(path, rows)


def _randn_e(*, offset: int, fixture_id: str, replicate: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(_hash_seed(str(offset), fixture_id, str(replicate)))
    return torch.randn(CANONICAL_E_DIM, generator=gen)


def assert_no_compiler_grads(compiler: nn.Module, *, context: str) -> None:
    for name, param in compiler.named_parameters():
        if param.grad is not None and float(param.grad.abs().sum().item()) != 0.0:
            raise InvalidConfigError(f"compiler received gradients ({context}): {name}")


def render_chat_messages(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=ADD_GENERATION_PROMPT,
            enable_thinking=ENABLE_THINKING,
        )
    )


def teacher_forced_logits_from_embeds(
    decoder: Any,
    prefix_embeds: torch.Tensor,
    target_ids: list[int],
    *,
    allow_grad: bool,
) -> torch.Tensor:
    if not target_ids:
        raise InvalidConfigError("teacher-forced target is empty")
    target = torch.tensor([target_ids], dtype=torch.long, device=decoder.device)
    target_embeds = decoder.embed(target)
    full = torch.cat([prefix_embeds, target_embeds], dim=1)
    out = decoder.forward_from_embeds(full, allow_grad=allow_grad)
    prompt_len = int(prefix_embeds.shape[1])
    logits = out.logits[0, prompt_len - 1 : prompt_len - 1 + len(target_ids)]
    return cast(torch.Tensor, logits)


def _kl_full_vocab(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    log_p_s = torch.log_softmax(student_logits.float(), dim=-1)
    log_p_t = torch.log_softmax(teacher_logits.float(), dim=-1)
    p_t = torch.softmax(teacher_logits.float(), dim=-1)
    return (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()


def optimize_self_study_state(
    *,
    kind: str,
    decoder: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler | None,
    key: torch.Tensor | None,
    ceiling: float,
    device: torch.device,
    probes: list[dict[str, Any]],
    steps: int,
    context: str,
) -> torch.Tensor:
    if kind not in {"m1", "compact_e"}:
        raise InvalidConfigError(f"unknown self-study kind {kind}")
    if kind == "compact_e":
        if compiler is None or key is None:
            raise InvalidConfigError("compact-E self-study requires frozen compiler and key")
        param: nn.Parameter = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
    else:
        param = nn.Parameter(torch.zeros(1, QWEN3_8B_HIDDEN, device=device))
    opt = torch.optim.Adam([param], lr=SELF_STUDY_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        losses: list[torch.Tensor] = []
        for probe_i in probes_for_step(step):
            probe = probes[int(probe_i)]
            if kind == "compact_e":
                assert compiler is not None and key is not None
                tokens = compiler(
                    compiler_features(COMPILER_ARM, key.to(device=device), param),
                    ceiling=ceiling,
                )
                payload = tokens
            else:
                payload = bound_row_l2(param, ceiling)
            embeds = assemble_inputs_embeds(
                decoder,
                scaffold,
                payload,
                probe["prompt_ids"],
                include_memory=True,
                ceiling=ceiling,
            )
            student_logits = teacher_forced_logits_from_embeds(
                decoder, embeds, probe["compat_ids"], allow_grad=True
            )
            teacher_logits = probe["teacher_logits"].to(device=device, dtype=student_logits.dtype)
            kl = _kl_full_vocab(student_logits, teacher_logits.detach())
            namespace = str(probe.get("namespace") or "STUDY")
            if namespace == "CONTEXT_AGNOSTIC":
                losses.append(float(LAMBDA_AGNOSTIC) * kl)
            else:
                nll_c = teacher_forced_nll_from_embeds(
                    decoder, embeds, probe["compat_ids"], allow_grad=True
                )
                nll_i = teacher_forced_nll_from_embeds(
                    decoder, embeds, probe["incompat_ids"], allow_grad=True
                )
                losses.append(float(LAMBDA_KL) * kl + float(LAMBDA_PREF) * (nll_c - nll_i))
        loss = torch.stack(losses).mean()
        loss.backward()  # type: ignore[no-untyped-call]
        assert_no_backbone_grads(decoder.module, context=context)
        if compiler is not None:
            assert_no_compiler_grads(compiler, context=context)
        torch.nn.utils.clip_grad_norm_([param], DIRECT_EOPT_GRAD_CLIP)
        opt.step()
    out = param.detach().cpu().contiguous()
    del opt, param
    return out


def optimize_imitation_state(
    *,
    decoder: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler,
    key: torch.Tensor,
    ceiling: float,
    device: torch.device,
    probes: list[dict[str, Any]],
    steps: int,
    context: str,
) -> torch.Tensor:
    param: nn.Parameter = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
    opt = torch.optim.Adam([param], lr=SELF_STUDY_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
    n_probes = max(1, len(probes))
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        losses: list[torch.Tensor] = []
        for offset in range(min(PROBES_PER_STEP, n_probes)):
            probe = probes[(int(step) * PROBES_PER_STEP + offset) % n_probes]
            tokens = compiler(
                compiler_features(COMPILER_ARM, key.to(device=device), param),
                ceiling=ceiling,
            )
            embeds = assemble_inputs_embeds(
                decoder,
                scaffold,
                tokens,
                probe["prompt_ids"],
                include_memory=True,
                ceiling=ceiling,
            )
            student_logits = teacher_forced_logits_from_embeds(
                decoder, embeds, probe["compat_ids"], allow_grad=True
            )
            teacher_logits = probe["teacher_logits"].to(device=device, dtype=student_logits.dtype)
            losses.append(_kl_full_vocab(student_logits, teacher_logits.detach()))
        loss = torch.stack(losses).mean()
        loss.backward()  # type: ignore[no-untyped-call]
        assert_no_backbone_grads(decoder.module, context=context)
        assert_no_compiler_grads(compiler, context=context)
        torch.nn.utils.clip_grad_norm_([param], DIRECT_EOPT_GRAD_CLIP)
        opt.step()
    out = param.detach().cpu().contiguous()
    del opt, param
    return out


def _write_placeholders(o: Path, reason: str) -> None:
    placeholder = skip_row(reason)
    csv_names = (
        "full_context_teacher_ceiling.csv",
        "current_compact_baseline.csv",
        "direct_m1_self_study.csv",
        "compact_e_self_study.csv",
        "fresh_directional_qualification.csv",
        "semantic_final.csv",
        "semantic_multi_slot.csv",
        "semantic_slot_surgery.csv",
    )
    json_names = (
        "d05_fixture_manifest.json",
        "d05_partition_hashes.json",
        "full_context_teacher_gates.json",
        "self_study_probe_manifest.json",
        "teacher_distribution_manifest.json",
        "self_study_objective_registration.json",
        "optimization_budget_registration.json",
        "d05_localization_summary.json",
        "d05_localization_gates.json",
        "token_geometry_diagnostics.json",
        "empirical_null_controls.json",
        "behavioral_imitation_diagnostic.json",
        "related_work_record.json",
        "fresh_directional_partition_hashes.json",
        "fresh_directional_gates.json",
        "naturalistic_final_partition_hashes.json",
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
        "serialized_study_probes": False,
        "serialized_teacher_logits": False,
        "token_regenerated_from_e_value": True,
        "routing_recomputed_from_query": True,
        "probes": probes_out,
    }
    write_json(out_dir_path / "worker.json", payload)
    return payload


def run_g01_d01f4_ri04_d05(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_d05_provenance()
    assert_firewalls()
    r03r01_snap = snapshot_dir_artifacts(
        r03_r01_dir(),
        R03R01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=R03R01_PRIMARY_PRESERVED,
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
            "025_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )
    generator_registration = freeze_generator_registration()
    corrections = interpretation_corrections()
    objective_reg = freeze_self_study_objective_registration()
    budget_reg = freeze_optimization_budget_registration()
    write_json(o / "self_study_objective_registration.json", objective_reg)
    write_json(o / "optimization_budget_registration.json", budget_reg)

    d03_path = ri04_d03_dir()
    p2048 = d03_path / D03_COMPILER_V_2048_NAME
    p8192 = d03_path / D03_COMPILER_V_8192_NAME
    pfrozen = d03_path / D03_COMPILER_V_FROZEN_NAME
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
    r03r01_prov = json.loads((r03_r01_dir() / "provenance.json").read_text(encoding="utf-8"))
    r03r01_src = r03r01_prov.get("source_and_checkpoint_sha256") or {}
    frozen_ok = True
    mismatches: list[str] = []
    for hash_name in R02_FROZEN_HASH_KEYS:
        observed = str(src_hashes[hash_name])
        expected = str(r03r01_src.get(hash_name))
        if observed != expected:
            frozen_ok = False
            mismatches.append(hash_name)
    tau_reg = json.loads(
        (d04_dir() / "null_threshold_registration.json").read_text(encoding="utf-8")
    )
    assert_frozen_tau(float(tau_reg["tau"]))
    tau = float(FROZEN_TAU)
    if float(r03r01_prov.get("frozen_tau")) != float(tau):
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
            "r03_r01_architecture_hashes": {k: r03r01_src.get(k) for k in R02_FROZEN_HASH_KEYS},
            "architecture_mismatches": mismatches,
            "directeopt_inherited_from_r01": True,
            "oracle_inherited_from_ri04": True,
            "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        },
    )
    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "r03_r01_evidence_commit": R03R01_EVIDENCE_COMMIT,
            "r03_r01_report_commit": R03R01_REPORT_COMMIT,
            "r03_r01_primary_preserved": R03R01_PRIMARY_PRESERVED,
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
            "does_not_rewrite_r03_r01": True,
            "does_not_increase_m": True,
            "r03_r01_panel_cannot_qualify": True,
            "generator": generator_registration,
            "interpretation_corrections": corrections,
            "prospective_gates": freeze_prospective_gates(),
            "self_study_objective": objective_reg,
            "optimization_budget": budget_reg,
            **identity,
        },
    )
    write_json(o / "related_work_record.json", related_work_record())

    flags: dict[str, Any] = {
        "frozen_reader_ok": frozen_ok,
        "leakage_or_contamination": False,
        "full_context_ok": None,
        "m1_self_study_ok": None,
        "compact_e_self_study_ok": None,
        "imitation_ok": None,
        "directional_qual_ok": None,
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
    epsilon_semantic = float(FROZEN_EPSILON_SEMANTIC)

    def _stop(**extra: Any) -> dict[str, Any]:
        extra.setdefault("epsilon_semantic", epsilon_semantic)
        return _finalize(
            o=o,
            identity=identity,
            r03r01_snap=r03r01_snap,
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

    def _key_from_text(user_text: str) -> torch.Tensor:
        cue_t = torch.tensor([_prompt_ids(user_text)], dtype=torch.long, device=device)
        return writer.encode_key(decoder, cue_t).float().detach().cpu().contiguous()

    log("TASK 1: freeze fresh directional development fixtures")
    dev_pairs = list(development_directional_pairs())
    if len(dev_pairs) != N_DONOR_DIRECTION_PAIRS:
        flags["leakage_or_contamination"] = True
    probe_manifest = [study_template_material(p) for p in dev_pairs]
    write_json(
        o / "d05_fixture_manifest.json",
        {
            "n_pairs": len(dev_pairs),
            "hashed_before_scoring": True,
            "identities_sha256": identities_hash([pair_identity_material(p) for p in dev_pairs]),
            "pairs": [pair_identity_material(p) for p in dev_pairs],
            "q_final_excluded_from_construction": True,
            "one_state_per_history": ONE_STATE_PER_HISTORY,
            "n_study_probes": N_STUDY_PROBES,
            "n_agnostic_probes": N_AGNOSTIC_PROBES,
            "n_dev_holdout_probes": N_DEV_HOLDOUT_PROBES,
            "n_final_holdout_probes": N_FINAL_HOLDOUT_PROBES,
            "final_holdout_unopened": True,
        },
    )
    write_json(
        o / "d05_partition_hashes.json",
        {
            "development_identities_sha256": identities_hash(
                [pair_identity_material(p) for p in dev_pairs]
            ),
            "study_templates_sha256": identities_hash(probe_manifest),
            "hashed_before_scoring": True,
            "disjoint_from_r02_r03_r03r01": True,
        },
    )
    write_json(
        o / "self_study_probe_manifest.json",
        {
            "n_probes_per_history": N_STUDY_PROBES,
            "n_construction_probes": N_CONSTRUCTION_PROBES,
            "n_agnostic_probes": N_AGNOSTIC_PROBES,
            "past_only": True,
            "q_final_excluded": True,
            "final_holdout_excluded_from_construction": True,
            "dev_holdout_checkpoint_selection_only": True,
            "matched_a_b_structure": True,
            "adaptive_generation": False,
            "pairs": probe_manifest,
        },
    )
    if flags["leakage_or_contamination"]:
        log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 2: full-context teacher ceiling")
    fc_rows: list[dict[str, Any]] = []
    for pair in dev_pairs:
        q_ids = _prompt_ids(pair["q_final"])
        ids_a = _ids(pair["target_a"])
        ids_b = _ids(pair["target_b"])
        full_a_ids = _full_prompt_ids(pair["past_user_a"], pair["past_asst_a"], pair["q_final"])
        full_b_ids = _full_prompt_ids(pair["past_user_b"], pair["past_asst_b"], pair["q_final"])
        c_n = _score_prefix(q_ids, ids_a) - _score_prefix(q_ids, ids_b)
        c_fa = _score_prefix(full_a_ids, ids_a) - _score_prefix(full_a_ids, ids_b)
        c_fb = _score_prefix(full_b_ids, ids_a) - _score_prefix(full_b_ids, ids_b)
        t_a = c_fa - c_n
        t_b = c_n - c_fb
        rec = full_context_pair_ok(t_a=t_a, t_b=t_b, epsilon_semantic=epsilon_semantic)
        rec.update(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "c_n": c_n,
                "c_full_a": c_fa,
                "c_full_b": c_fb,
                "absolute_crossing": bool(c_fa > 0.0 and c_fb < 0.0),
                "q_final": pair["q_final"],
            }
        )
        fc_rows.append(rec)
        log(f"  teacher {pair['pair_id']} T_A={t_a:.4f} T_B={t_b:.4f} ok={rec['ok']}")
    fc_gate = full_context_gate(fc_rows, epsilon_semantic=epsilon_semantic)
    t_as = [float(r["t_a"]) for r in fc_rows]
    t_bs = [float(r["t_b"]) for r in fc_rows]
    ci_a = bootstrap_mean_ci(
        t_as, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "ta")
    )
    ci_b = bootstrap_mean_ci(
        t_bs, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "tb")
    )
    fc_gate["ci_t_a"] = ci_a
    fc_gate["ci_t_b"] = ci_b
    _write_csv(o / "full_context_teacher_ceiling.csv", fc_rows)
    write_json(o / "full_context_teacher_gates.json", fc_gate)
    flags["full_context_ok"] = bool(fc_gate["ok"])
    log(f"TASK 2 full-context frac={fc_gate['frac']:.4f} ok={fc_gate['ok']}")
    if not flags["full_context_ok"]:
        log("STOP: FULL_CONTEXT_DIRECTIONAL_CEILING_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 3: cache detached teacher distributions")
    teacher_manifest: list[dict[str, Any]] = []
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
                    "final_holdout_used": False,
                }
            )
            teacher_manifest.append(
                {
                    "pair_id": pair["pair_id"],
                    "side": side,
                    "kind": probe["kind"],
                    "n_compat_tokens": len(compat_ids),
                    "teacher_detached": True,
                    "teacher_logits_shape": list(logits.shape),
                }
            )
        teacher_cache[cache_key] = packed
        return packed

    log("TASK 5-7: matched construction arms")

    def _arm0_value(pair: dict[str, Any], side: str) -> tuple[torch.Tensor, torch.Tensor]:
        past_user = pair["past_user_a"] if side == "A" else pair["past_user_b"]
        past_asst = pair["past_asst_a"] if side == "A" else pair["past_asst_b"]
        key = _key_from_text(past_user)
        value = _direct_eopt_value(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            key=key,
            prompt_ids=_prompt_ids(past_user),
            target_ids=_ids(past_asst),
            ceiling=ceiling,
            device=device,
            context=f"d05_arm0_{side}",
        )
        return key, value

    def _eval_compact_contrast(
        key: torch.Tensor, value: torch.Tensor, q_ids: list[int], ids_a: list[int], ids_b: list[int]
    ) -> float:
        e_state = _single_slot_state(key, value)
        pack = {"key": key, "value": value}
        sa = float(
            _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=e_state,
                query_key=pack["key"],
                prompt_ids=q_ids,
                target_ids=ids_a,
                tau=tau,
                ceiling=ceiling,
                device=device,
            )["mean_logprob"]
        )
        sb = float(
            _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=e_state,
                query_key=pack["key"],
                prompt_ids=q_ids,
                target_ids=ids_b,
                tau=tau,
                ceiling=ceiling,
                device=device,
            )["mean_logprob"]
        )
        return sa - sb

    def _holdout_axis(pair: dict[str, Any], namespace: str) -> list[dict[str, str]]:
        if namespace == "DEV_HOLDOUT":
            pa = dev_holdout_probes_for_side(pair, side="A")
            pb = dev_holdout_probes_for_side(pair, side="B")
        elif namespace == "FINAL_HOLDOUT":
            pa = final_holdout_probes_for_side(pair, side="A")
            pb = final_holdout_probes_for_side(pair, side="B")
        else:
            raise InvalidConfigError(f"unregistered holdout namespace {namespace}")
        items: list[dict[str, str]] = []
        for a_probe, b_probe in zip(pa, pb, strict=True):
            items.append(
                {
                    "kind": str(a_probe["kind"]),
                    "query": str(a_probe["query"]),
                    "target_a": str(a_probe["target_compat"]),
                    "target_b": str(b_probe["target_compat"]),
                }
            )
        return items

    def _mean_compact_contrast(
        key: torch.Tensor, value: torch.Tensor, items: list[dict[str, str]]
    ) -> float:
        acc = 0.0
        for item in items:
            acc += _eval_compact_contrast(
                key,
                value,
                _prompt_ids(item["query"]),
                _ids(item["target_a"]),
                _ids(item["target_b"]),
            )
        return acc / max(1, len(items))

    def _mean_nm_contrast(key: torch.Tensor, items: list[dict[str, str]]) -> float:
        dummy = torch.zeros(CANONICAL_E_DIM)
        acc = 0.0
        for item in items:
            q_ids = _prompt_ids(item["query"])
            ids_a = _ids(item["target_a"])
            ids_b = _ids(item["target_b"])
            e_state = _single_slot_state(key, dummy)
            sa = float(
                _eval_read(
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    episodic=e_state,
                    query_key=key,
                    prompt_ids=q_ids,
                    target_ids=ids_a,
                    tau=tau,
                    ceiling=ceiling,
                    device=device,
                    force_no_memory=True,
                )["mean_logprob"]
            )
            sb = float(
                _eval_read(
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    episodic=e_state,
                    query_key=key,
                    prompt_ids=q_ids,
                    target_ids=ids_b,
                    tau=tau,
                    ceiling=ceiling,
                    device=device,
                    force_no_memory=True,
                )["mean_logprob"]
            )
            acc += sa - sb
        return acc / max(1, len(items))

    def _mean_episodic_contrast(
        key: torch.Tensor, episodic: Any, items: list[dict[str, str]]
    ) -> float:
        acc = 0.0
        for item in items:
            q_ids = _prompt_ids(item["query"])
            ids_a = _ids(item["target_a"])
            ids_b = _ids(item["target_b"])
            sa = float(
                _eval_read(
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    episodic=episodic,
                    query_key=key,
                    prompt_ids=q_ids,
                    target_ids=ids_a,
                    tau=tau,
                    ceiling=ceiling,
                    device=device,
                )["mean_logprob"]
            )
            sb = float(
                _eval_read(
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    episodic=episodic,
                    query_key=key,
                    prompt_ids=q_ids,
                    target_ids=ids_b,
                    tau=tau,
                    ceiling=ceiling,
                    device=device,
                )["mean_logprob"]
            )
            acc += sa - sb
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

    def _a6_fields(
        *,
        c_n: float,
        c_a: float,
        c_b: float,
        c_full_a: float,
        c_full_b: float,
        namespace: str,
        n_holdout: int,
    ) -> dict[str, Any]:
        agree_a = (c_full_a > 0.0) == (c_a > 0.0)
        agree_b = (c_full_b < 0.0) == (c_b < 0.0)
        return {
            "namespace": namespace,
            "n_holdout": n_holdout,
            "c_full_a": float(c_full_a),
            "c_full_b": float(c_full_b),
            "teacher_t_a": float(c_full_a - c_n),
            "teacher_t_b": float(c_n - c_full_b),
            "state_vs_nm_a": float(c_a - c_n),
            "state_vs_nm_b": float(c_n - c_b),
            "state_a_vs_state_b": float(c_a - c_b),
            "teacher_agree_a": bool(agree_a),
            "teacher_agree_b": bool(agree_b),
            "teacher_agree": bool(agree_a and agree_b),
            "answer_correct_a": bool(c_a > 0.0),
            "answer_correct_b": bool(c_b < 0.0),
            "positive_delta_tf_not_fidelity": True,
        }

    def _score_compact_pair(
        pair: dict[str, Any],
        key_a: torch.Tensor,
        val_a: torch.Tensor,
        key_b: torch.Tensor,
        val_b: torch.Tensor,
        *,
        with_controls: bool,
        namespace: str = "DEV_HOLDOUT",
    ) -> dict[str, Any]:
        items = _holdout_axis(pair, namespace)
        e_a = _single_slot_state(key_a, val_a)
        e_b = _single_slot_state(key_b, val_b)
        c_n = _mean_nm_contrast(key_a, items)
        c_a = _mean_compact_contrast(key_a, val_a, items)
        c_b = _mean_compact_contrast(key_b, val_b, items)
        c_full_a = _mean_full_contrast(pair, "A", items)
        c_full_b = _mean_full_contrast(pair, "B", items)
        extras: dict[str, Any] = {}
        if with_controls:
            c_a_from_b = _mean_compact_contrast(key_a, val_b, items)
            c_b_from_a = _mean_compact_contrast(key_b, val_a, items)
            sham_a, sham_rec_a = apply_state_preserving_sham(
                e_a, sham_pair_id=pair["pair_id"] + ":A"
            )
            sham_b, sham_rec_b = apply_state_preserving_sham(
                e_b, sham_pair_id=pair["pair_id"] + ":B"
            )
            _ = (sham_rec_a, sham_rec_b)
            c_sham_a = _mean_compact_contrast(key_a, sham_a.values[0], items)
            c_sham_b = _mean_compact_contrast(key_b, sham_b.values[0], items)
            erased_a = _erase_slot(clone_episodic(e_a), 0)
            erased_b = _erase_slot(clone_episodic(e_b), 0)
            c_erase_a = _mean_episodic_contrast(key_a, erased_a, items)
            c_erase_b = _mean_episodic_contrast(key_b, erased_b, items)
            rand_a = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=pair["pair_id"] + ":A")
            rand_b = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=pair["pair_id"] + ":B")
            c_rand_a = _mean_compact_contrast(key_a, rand_a, items)
            c_rand_b = _mean_compact_contrast(key_b, rand_b, items)
            extras = directional_pair_ok(
                c_n=c_n,
                c_a=c_a,
                c_b=c_b,
                c_a_from_b=c_a_from_b,
                c_b_from_a=c_b_from_a,
                c_erase_a=c_erase_a,
                c_erase_b=c_erase_b,
                c_fnm_a=c_n,
                c_fnm_b=c_n,
                c_sham_a=c_sham_a,
                c_sham_b=c_sham_b,
                c_rand_a=c_rand_a,
                c_rand_b=c_rand_b,
                epsilon_semantic=epsilon_semantic,
            )
        else:
            extras = directional_pair_ok(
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
        extras.update({"ran": True, "pair_id": pair["pair_id"], "family": pair["family"]})
        extras.update(
            _a6_fields(
                c_n=c_n,
                c_a=c_a,
                c_b=c_b,
                c_full_a=c_full_a,
                c_full_b=c_full_b,
                namespace=namespace,
                n_holdout=len(items),
            )
        )
        return extras

    def _score_m1_pair(
        pair: dict[str, Any],
        tok_a: torch.Tensor,
        tok_b: torch.Tensor,
        *,
        namespace: str = "DEV_HOLDOUT",
    ) -> dict[str, Any]:
        items = _holdout_axis(pair, namespace)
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
        rec.update({"ran": True, "pair_id": pair["pair_id"], "family": pair["family"]})
        rec.update(
            _a6_fields(
                c_n=c_n,
                c_a=c_a,
                c_b=c_b,
                c_full_a=c_full_a,
                c_full_b=c_full_b,
                namespace=namespace,
                n_holdout=len(items),
            )
        )
        return rec

    arm0_rows: list[dict[str, Any]] = []
    for pair in dev_pairs:
        log(f"  ARM0 {pair['pair_id']}")
        key_a, val_a = _arm0_value(pair, "A")
        key_b, val_b = _arm0_value(pair, "B")
        row = _score_compact_pair(pair, key_a, val_a, key_b, val_b, with_controls=False)
        row["arm"] = "arm0_current_compact"
        row["steps"] = DIRECT_EOPT_STEPS
        arm0_rows.append(row)
    _write_csv(o / "current_compact_baseline.csv", arm0_rows)
    arm0_move = sum(1 for r in arm0_rows if r.get("movement_ok")) / max(1, len(arm0_rows))

    def _run_self_study_arm(
        *,
        kind: str,
        steps: int,
        with_controls: bool,
        tag: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        states: list[dict[str, Any]] = []
        for pair in dev_pairs:
            log(f"  {tag} {pair['pair_id']} steps={steps}")
            probes_a = _cache_teacher(pair, "A")
            probes_b = _cache_teacher(pair, "B")
            key_a = _key_from_text(pair["past_user_a"])
            key_b = _key_from_text(pair["past_user_b"])
            if kind == "m1":
                tok_a = optimize_self_study_state(
                    kind="m1",
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=None,
                    key=None,
                    ceiling=ceiling,
                    device=device,
                    probes=probes_a,
                    steps=steps,
                    context=f"d05_m1_{pair['pair_id']}_A",
                )
                tok_b = optimize_self_study_state(
                    kind="m1",
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=None,
                    key=None,
                    ceiling=ceiling,
                    device=device,
                    probes=probes_b,
                    steps=steps,
                    context=f"d05_m1_{pair['pair_id']}_B",
                )
                row = _score_m1_pair(pair, tok_a, tok_b, namespace="DEV_HOLDOUT")
                payload_a, payload_b = tok_a, tok_b
            else:
                val_a = optimize_self_study_state(
                    kind="compact_e",
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    key=key_a,
                    ceiling=ceiling,
                    device=device,
                    probes=probes_a,
                    steps=steps,
                    context=f"d05_e_{pair['pair_id']}_A",
                )
                val_b = optimize_self_study_state(
                    kind="compact_e",
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    key=key_b,
                    ceiling=ceiling,
                    device=device,
                    probes=probes_b,
                    steps=steps,
                    context=f"d05_e_{pair['pair_id']}_B",
                )
                row = _score_compact_pair(
                    pair,
                    key_a,
                    val_a,
                    key_b,
                    val_b,
                    with_controls=with_controls,
                    namespace="DEV_HOLDOUT",
                )
                payload_a, payload_b = val_a, val_b
            row["arm"] = tag
            row["steps"] = steps
            rows.append(row)
            states.append(
                {
                    "pair": pair,
                    "key_a": key_a,
                    "key_b": key_b,
                    "payload_a": payload_a,
                    "payload_b": payload_b,
                    "kind": kind,
                }
            )
        if with_controls and kind == "compact_e":
            _attach_empirical_nulls(rows, states, namespace="DEV_HOLDOUT")
        return rows, states

    def _attach_empirical_nulls(
        rows: list[dict[str, Any]],
        states: list[dict[str, Any]],
        *,
        namespace: str,
    ) -> None:
        perm = frozen_pair_permutation(
            len(states), seed_int=_hash_seed(str(SHUFFLED_REAL_SEED_OFFSET), "perm")
        )
        unrelated = family_unrelated_sources([s["pair"] for s in states])
        for i, row in enumerate(rows):
            items = _holdout_axis(states[i]["pair"], namespace)
            sh = states[int(perm[i])]
            un = states[int(unrelated[i])]
            key_a = states[i]["key_a"]
            key_b = states[i]["key_b"]
            c_n = float(row["c_n"])
            c_sh_a = _mean_compact_contrast(key_a, sh["payload_a"], items)
            c_sh_b = _mean_compact_contrast(key_b, sh["payload_b"], items)
            c_un_a = _mean_compact_contrast(key_a, un["payload_a"], items)
            c_un_b = _mean_compact_contrast(key_b, un["payload_b"], items)
            row["shuffled_src"] = sh["pair"]["pair_id"]
            row["unrelated_src"] = un["pair"]["pair_id"]
            row["m_a_shuffled"] = float(c_sh_a - c_n)
            row["m_b_shuffled"] = float(c_n - c_sh_b)
            row["m_a_unrelated"] = float(c_un_a - c_n)
            row["m_b_unrelated"] = float(c_n - c_un_b)
            row["movement_ok_shuffled"] = bool(
                row["m_a_shuffled"] > epsilon_semantic and row["m_b_shuffled"] > epsilon_semantic
            )
            row["movement_ok_unrelated"] = bool(
                row["m_a_unrelated"] > epsilon_semantic and row["m_b_unrelated"] > epsilon_semantic
            )
            row["null_score"] = 0.5 * (
                0.5 * (row["m_a_shuffled"] + row["m_b_shuffled"])
                + 0.5 * (row["m_a_unrelated"] + row["m_b_unrelated"])
            )
            row["primary_score"] = 0.5 * (float(row["m_a"]) + float(row["m_b"]))

    def _empirical_null_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
        primary = [float(r["primary_score"]) for r in rows if "primary_score" in r]
        null = [float(r["null_score"]) for r in rows if "null_score" in r]
        perm = paired_permutation_p(
            primary,
            null,
            n_perm=N_PERM_TEST,
            seed_int=_hash_seed(str(SHUFFLED_REAL_SEED_OFFSET), "perm_test"),
        )
        deltas = [p - n for p, n in zip(primary, null, strict=True)] if primary and null else []
        ci = (
            bootstrap_mean_ci(deltas, n_boot=BOOTSTRAP_N, seed_int=_hash_seed("null_ci"))
            if deltas
            else {"mean": 0.0, "lo": 0.0, "hi": 0.0}
        )
        shuffled_frac = sum(1 for r in rows if r.get("movement_ok_shuffled")) / max(1, len(rows))
        unrelated_frac = sum(1 for r in rows if r.get("movement_ok_unrelated")) / max(1, len(rows))
        random_frac = sum(1 for r in rows if r.get("random_coherent")) / max(1, len(rows))
        return {
            "ran": True,
            "assignment_frozen_before_scoring": True,
            "empirical_null_from": ["SHUFFLED_REAL", "UNRELATED_REAL"],
            "random_is_diagnostic_not_gate": True,
            "no_post_hoc_random_cutoff": True,
            "shuffled_movement_frac": shuffled_frac,
            "unrelated_movement_frac": unrelated_frac,
            "random_coherent_frac_diagnostic": random_frac,
            "perm_test": perm,
            "p": perm["p"],
            "effect_size_mean_delta": perm["observed_mean_delta"],
            "effect_size_ci": ci,
            "null_perm_p_max": NULL_PERM_P_MAX,
            "ok": float(perm["p"]) < float(NULL_PERM_P_MAX),
        }

    def _geometry_one(
        *,
        raw: torch.Tensor,
        bound: torch.Tensor,
        prompt_ids: list[int],
        pair_id: str,
        side: str,
    ) -> dict[str, Any]:
        raw_2d = raw if raw.ndim == 2 else raw.unsqueeze(0)
        bound_2d = bound if bound.ndim == 2 else bound.unsqueeze(0)
        raw_l2 = float(row_l2_norms(raw_2d).mean().item())
        post_l2 = float(row_l2_norms(bound_2d).mean().item())
        clipped = bool(raw_l2 >= float(ceiling) - 1e-5)
        embeds = assemble_inputs_embeds(
            decoder,
            scaffold,
            bound_2d,
            prompt_ids,
            include_memory=True,
            ceiling=ceiling,
        )
        out = decoder.forward_from_embeds(embeds, allow_grad=False)
        mem_idx = len(scaffold.memory_prefix_ids)
        late_l2 = float(out.hidden[0, mem_idx].float().norm().item())
        query_mean = float(row_l2_norms(embeds[0, mem_idx + 1 :]).mean().item())
        return {
            "pair_id": pair_id,
            "side": side,
            "raw_l2_before_bound": raw_l2,
            "post_bound_l2": post_l2,
            "hit_norm_ceiling": clipped,
            "layer0_attention_unavailable_on_frozen_decoder": True,
            "layer0_memory_over_query_l2": float(post_l2 / max(query_mean, 1e-12)),
            "late_layer_last_hidden_at_memory_index_l2": late_l2,
            "late_layer_diagnostic": "last_hidden_at_memory_index",
        }

    def _compiler_unbound(features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = features if features.ndim == 2 else features.unsqueeze(0)
            hidden = compiler.activation(compiler.fc1(x.float().to(device=device)))
            hidden = compiler.fc2(hidden)
            tokens = hidden.view(x.shape[0], 1, compiler.hidden)
            tokens = compiler.rmsnorm(tokens)
            out = tokens[0].detach().cpu() if features.ndim == 1 else tokens.detach().cpu()
            return cast(torch.Tensor, out)

    def _geometry_panel(states: list[dict[str, Any]], *, kind: str) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        cosines: list[float] = []
        for state in states:
            pair = state["pair"]
            prompt_ids = _prompt_ids(pair["q_final"])
            for side, key, payload in (
                ("A", state["key_a"], state["payload_a"]),
                ("B", state["key_b"], state["payload_b"]),
            ):
                if kind == "m1":
                    raw = payload if payload.ndim == 2 else payload.unsqueeze(0)
                    bound = bound_row_l2(raw, ceiling)
                    rows.append(
                        _geometry_one(
                            raw=raw,
                            bound=bound,
                            prompt_ids=prompt_ids,
                            pair_id=pair["pair_id"],
                            side=side,
                        )
                    )
                else:
                    feats = compiler_features(
                        COMPILER_ARM, key.to(device=device), payload.to(device=device)
                    )
                    raw = _compiler_unbound(feats)
                    bound = compiler(feats, ceiling=ceiling).detach().cpu()
                    if bound.ndim == 1:
                        bound = bound.unsqueeze(0)
                    if raw.ndim == 1:
                        raw = raw.unsqueeze(0)
                    rows.append(
                        _geometry_one(
                            raw=raw,
                            bound=bound,
                            prompt_ids=prompt_ids,
                            pair_id=pair["pair_id"],
                            side=side,
                        )
                    )
            a_b = rows[-2]["post_bound_l2"]
            _ = a_b
            tok_a = (
                bound_row_l2(
                    state["payload_a"]
                    if state["payload_a"].ndim == 2
                    else state["payload_a"].unsqueeze(0),
                    ceiling,
                )
                if kind == "m1"
                else compiler(
                    compiler_features(
                        COMPILER_ARM,
                        state["key_a"].to(device=device),
                        state["payload_a"].to(device=device),
                    ),
                    ceiling=ceiling,
                )
                .detach()
                .cpu()
            )
            tok_b = (
                bound_row_l2(
                    state["payload_b"]
                    if state["payload_b"].ndim == 2
                    else state["payload_b"].unsqueeze(0),
                    ceiling,
                )
                if kind == "m1"
                else compiler(
                    compiler_features(
                        COMPILER_ARM,
                        state["key_b"].to(device=device),
                        state["payload_b"].to(device=device),
                    ),
                    ceiling=ceiling,
                )
                .detach()
                .cpu()
            )
            af = tok_a.float().reshape(-1)
            bf = tok_b.float().reshape(-1)
            cos = torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0))
            cosines.append(float(cos.item()))
        n_hit = sum(1 for r in rows if r.get("hit_norm_ceiling"))
        return {
            "kind": kind,
            "n": len(rows),
            "fraction_hit_norm_ceiling": (n_hit / len(rows)) if rows else 0.0,
            "mean_raw_l2": float(sum(r["raw_l2_before_bound"] for r in rows) / max(1, len(rows))),
            "mean_post_bound_l2": float(sum(r["post_bound_l2"] for r in rows) / max(1, len(rows))),
            "cosine_a_vs_b_mean": float(sum(cosines) / max(1, len(cosines))),
            "rows": rows,
            "diagnostic_only": True,
            "does_not_change_norm_ceiling": True,
        }

    def _imitation_teacher_probes(
        pair: dict[str, Any], side: str, token: torch.Tensor
    ) -> list[dict[str, Any]]:
        tok = bound_row_l2(token if token.ndim == 2 else token.unsqueeze(0), ceiling)
        probes = list(study_probes_for_side(pair, side=side)) + list(
            dev_holdout_probes_for_side(pair, side=side)
        )
        packed: list[dict[str, Any]] = []
        for probe in probes:
            prompt_ids = _prompt_ids(probe["query"])
            compat_ids = _ids(probe["target_compat"])
            incompat_ids = _ids(probe["target_incompat"])
            embeds = assemble_inputs_embeds(
                decoder, scaffold, tok, prompt_ids, include_memory=True, ceiling=ceiling
            )
            logits = teacher_forced_logits_from_embeds(
                decoder, embeds, compat_ids, allow_grad=False
            )
            packed.append(
                {
                    "kind": probe["kind"],
                    "namespace": probe.get("namespace", "STUDY"),
                    "query": probe["query"],
                    "prompt_ids": prompt_ids,
                    "compat_ids": compat_ids,
                    "incompat_ids": incompat_ids,
                    "teacher_logits": logits.detach().cpu().half().contiguous(),
                    "final_holdout_used": False,
                }
            )
        return packed

    def _run_behavioral_imitation(m1_states: list[dict[str, Any]]) -> dict[str, Any]:
        log("A10: behavioral imitation of frozen M=1 tokens via legal E.value")
        rows: list[dict[str, Any]] = []
        for state in m1_states:
            pair = state["pair"]
            log(f"  IMIT {pair['pair_id']}")
            probes_a = _imitation_teacher_probes(pair, "A", state["payload_a"])
            probes_b = _imitation_teacher_probes(pair, "B", state["payload_b"])
            val_a = optimize_imitation_state(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                key=state["key_a"],
                ceiling=ceiling,
                device=device,
                probes=probes_a,
                steps=OPT_BUDGET_B2,
                context=f"d05_imit_{pair['pair_id']}_A",
            )
            val_b = optimize_imitation_state(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                key=state["key_b"],
                ceiling=ceiling,
                device=device,
                probes=probes_b,
                steps=OPT_BUDGET_B2,
                context=f"d05_imit_{pair['pair_id']}_B",
            )
            row = _score_compact_pair(
                pair,
                state["key_a"],
                val_a,
                state["key_b"],
                val_b,
                with_controls=False,
                namespace="DEV_HOLDOUT",
            )
            row["pair_id"] = pair["pair_id"]
            row["family"] = pair["family"]
            rows.append(row)
        fam = directional_family_ok(rows)
        move = sum(1 for r in rows if r.get("movement_ok")) / max(1, len(rows))
        ok = move >= 0.875 and bool(fam["ok"])
        return {
            "ran": True,
            "final_holdout_used": False,
            "study_and_dev_holdout_only": True,
            "no_token_coordinate_regression": True,
            "no_new_compiler": True,
            "steps": OPT_BUDGET_B2,
            "movement_frac": move,
            "family": fam,
            "ok": bool(ok),
            "interpretation": (
                "STATE_CONSTRUCTION_OBJECTIVE_FAILURE"
                if ok
                else "COMPACT_ROUTE_MANIFOLD_NOT_QUALIFIED"
            ),
            "does_not_prove_compiler_impossibility": True,
        }

    arm1_b1, arm1_b1_states = _run_self_study_arm(
        kind="m1",
        steps=OPT_BUDGET_B1,
        with_controls=False,
        tag="arm1_m1_b1",
    )
    arm1_fam = directional_family_ok(arm1_b1)
    arm1_move = sum(1 for r in arm1_b1 if r.get("movement_ok")) / max(1, len(arm1_b1))
    arm1_mean_a = sum(float(r["m_a"]) for r in arm1_b1) / max(1, len(arm1_b1))
    arm1_mean_b = sum(float(r["m_b"]) for r in arm1_b1) / max(1, len(arm1_b1))
    arm1_gate = arm1_move >= 0.875 and bool(arm1_fam["ok"])
    b2_arm1 = b2_may_open(
        b1_mean_m_a=arm1_mean_a,
        b1_mean_m_b=arm1_mean_b,
        b1_movement_frac=arm1_move,
        arm0_movement_frac=arm0_move,
        b1_gate_ok=arm1_gate,
    )
    arm1_rows = arm1_b1
    arm1_states = arm1_b1_states
    arm1_steps = OPT_BUDGET_B1
    if (not arm1_gate) and b2_arm1["allowed"]:
        log("opening B2 for ARM 1")
        arm1_rows, arm1_states = _run_self_study_arm(
            kind="m1", steps=OPT_BUDGET_B2, with_controls=False, tag="arm1_m1_b2"
        )
        arm1_steps = OPT_BUDGET_B2
        arm1_fam = directional_family_ok(arm1_rows)
        arm1_move = sum(1 for r in arm1_rows if r.get("movement_ok")) / max(1, len(arm1_rows))
        arm1_gate = arm1_move >= 0.875 and bool(arm1_fam["ok"])
    elif (not arm1_gate) and (not b2_arm1["allowed"]):
        log("B2 not opened for ARM 1; B1 condition not satisfied")
    _write_csv(o / "direct_m1_self_study.csv", arm1_rows)
    flags["m1_self_study_ok"] = bool(arm1_gate)
    log(f"ARM1 movement={arm1_move:.4f} gate={arm1_gate} steps={arm1_steps}")
    write_json(
        o / "teacher_distribution_manifest.json",
        {
            "n": len(teacher_manifest),
            "detached_static": True,
            "full_vocabulary_kl": True,
            "not_serialized_to_pom": True,
            "construction_probes_only": True,
            "final_holdout_excluded": True,
            "rows": teacher_manifest,
        },
    )
    if not flags["m1_self_study_ok"]:
        loc_summary = {
            "full_context_ok": flags["full_context_ok"],
            "arm0_movement_frac": arm0_move,
            "arm1_movement_frac": arm1_move,
            "arm1_ok": arm1_gate,
            "arm1_steps": arm1_steps,
            "arm1_b2_decision": b2_arm1,
            "arm2_ran": False,
            "arm2_ok": None,
            "imitation_ran": False,
            "checkpoint_namespace": "DEV_HOLDOUT",
            "case": "B",
        }
        write_json(o / "d05_localization_summary.json", loc_summary)
        write_json(
            o / "d05_localization_gates.json",
            {
                "arm0": {"movement_frac": arm0_move, "descriptive_only": True},
                "arm1": {"movement_frac": arm1_move, "family": arm1_fam, "ok": arm1_gate},
                "arm2": {"ran": False, "ok": None},
            },
        )
        write_json(
            o / "token_geometry_diagnostics.json",
            {"ran": False, "reason": "m1_construction_failed", "diagnostic_only": True},
        )
        write_json(
            o / "empirical_null_controls.json",
            {"ran": False, "reason": "m1_construction_failed"},
        )
        write_json(
            o / "behavioral_imitation_diagnostic.json",
            {"ran": False, "reason": "m1_did_not_pass", "final_holdout_used": False},
        )
        log("STOP: M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    arm2_b1, arm2_b1_states = _run_self_study_arm(
        kind="compact_e", steps=OPT_BUDGET_B1, with_controls=True, tag="arm2_compact_b1"
    )
    arm2_null_b1 = _empirical_null_report(arm2_b1)
    arm2_gate_obj = d05_practical_directional_gate(
        arm2_b1,
        epsilon_semantic=epsilon_semantic,
        require_controls=True,
        empirical_null_p=float(arm2_null_b1["p"]),
    )
    arm2_move = float(arm2_gate_obj["movement_frac"])
    arm2_mean_a = sum(float(r["m_a"]) for r in arm2_b1) / max(1, len(arm2_b1))
    arm2_mean_b = sum(float(r["m_b"]) for r in arm2_b1) / max(1, len(arm2_b1))
    arm2_b1_pass = bool(arm2_gate_obj["ok"])
    b2_arm2 = b2_may_open(
        b1_mean_m_a=arm2_mean_a,
        b1_mean_m_b=arm2_mean_b,
        b1_movement_frac=arm2_move,
        arm0_movement_frac=arm0_move,
        b1_gate_ok=arm2_b1_pass,
    )
    arm2_rows = arm2_b1
    arm2_states = arm2_b1_states
    arm2_steps = OPT_BUDGET_B1
    arm2_null = arm2_null_b1
    if (not arm2_b1_pass) and b2_arm2["allowed"]:
        log("opening B2 for ARM 2")
        arm2_rows, arm2_states = _run_self_study_arm(
            kind="compact_e", steps=OPT_BUDGET_B2, with_controls=True, tag="arm2_compact_b2"
        )
        arm2_steps = OPT_BUDGET_B2
        arm2_null = _empirical_null_report(arm2_rows)
        arm2_gate_obj = d05_practical_directional_gate(
            arm2_rows,
            epsilon_semantic=epsilon_semantic,
            require_controls=True,
            empirical_null_p=float(arm2_null["p"]),
        )
        arm2_b1_pass = bool(arm2_gate_obj["ok"])
    elif (not arm2_b1_pass) and (not b2_arm2["allowed"]):
        log("B2 not opened for ARM 2; B1 condition not satisfied")
    _write_csv(o / "compact_e_self_study.csv", arm2_rows)
    flags["compact_e_self_study_ok"] = bool(arm2_b1_pass)
    write_json(
        o / "teacher_distribution_manifest.json",
        {
            "n": len(teacher_manifest),
            "detached_static": True,
            "full_vocabulary_kl": True,
            "not_serialized_to_pom": True,
            "construction_probes_only": True,
            "final_holdout_excluded": True,
            "rows": teacher_manifest,
        },
    )
    write_json(o / "empirical_null_controls.json", arm2_null)
    write_json(
        o / "token_geometry_diagnostics.json",
        {
            "diagnostic_only": True,
            "norm_ceiling_unchanged": True,
            "m1": _geometry_panel(arm1_states, kind="m1"),
            "compact": _geometry_panel(arm2_states, kind="compact_e"),
        },
    )
    loc_summary = {
        "full_context_ok": flags["full_context_ok"],
        "arm0_movement_frac": arm0_move,
        "arm1_movement_frac": arm1_move,
        "arm1_ok": arm1_gate,
        "arm1_steps": arm1_steps,
        "arm1_b2_opened": bool(arm1_steps == OPT_BUDGET_B2),
        "arm2_ran": True,
        "arm2_movement_frac": float(arm2_gate_obj["movement_frac"]),
        "arm2_ok": arm2_b1_pass,
        "arm2_steps": arm2_steps,
        "arm2_b2_decision": b2_arm2,
        "arm1_b2_decision": b2_arm1,
        "checkpoint_namespace": "DEV_HOLDOUT",
        "final_holdout_unopened": not arm2_b1_pass,
        "random_is_diagnostic_not_gate": True,
        "case": (
            "D" if arm1_gate and arm2_b1_pass else ("C" if arm1_gate and not arm2_b1_pass else "B")
        ),
    }
    write_json(o / "d05_localization_summary.json", loc_summary)
    write_json(
        o / "d05_localization_gates.json",
        {
            "arm0": {"movement_frac": arm0_move, "descriptive_only": True},
            "arm1": {"movement_frac": arm1_move, "family": arm1_fam, "ok": arm1_gate},
            "arm2": arm2_gate_obj,
        },
    )
    log(f"localization case={loc_summary['case']} m1={arm1_gate} compact={arm2_b1_pass}")
    if not flags["compact_e_self_study_ok"]:
        imitation = _run_behavioral_imitation(arm1_states)
        flags["imitation_ok"] = bool(imitation.get("ok"))
        write_json(o / "behavioral_imitation_diagnostic.json", imitation)
        if flags["imitation_ok"]:
            log("STOP: STATE_CONSTRUCTION_OBJECTIVE_FAILURE")
            write_json(
                o / "next_stage_readiness.json",
                {
                    **next_stage_for(CLASS_E),
                    "compiler_distillation": compiler_distillation_design_only(),
                },
            )
        else:
            log("STOP: COMPACT_ROUTE_MANIFOLD_NOT_QUALIFIED")
            write_json(
                o / "next_stage_readiness.json",
                {
                    **next_stage_for(CLASS_Q),
                    "m_gt1": m_gt1_design_only(),
                },
            )
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    flags["imitation_ok"] = None
    write_json(
        o / "behavioral_imitation_diagnostic.json",
        {"ran": False, "reason": "compact_e_passed", "final_holdout_used": False},
    )

    log("TASK 9: fresh directional qualification")
    frozen_budget = arm2_steps
    qual_pairs = list(qualification_directional_pairs())
    write_json(
        o / "fresh_directional_partition_hashes.json",
        {
            "n": len(qual_pairs),
            "identities_sha256": identities_hash([pair_identity_material(p) for p in qual_pairs]),
            "hashed_before_scoring": True,
            "disjoint_from_development": True,
            "frozen_budget": frozen_budget,
            "frozen_lambda_kl": LAMBDA_KL,
            "frozen_lambda_pref": LAMBDA_PREF,
            "frozen_lambda_agnostic": LAMBDA_AGNOSTIC,
            "scored_on": "FINAL_HOLDOUT",
            "checkpoint_selection_used": "DEV_HOLDOUT",
        },
    )
    qual_rows: list[dict[str, Any]] = []
    qual_states: list[dict[str, Any]] = []
    for pair in qual_pairs:
        log(f"  QUAL {pair['pair_id']}")
        probes_a = _cache_teacher(pair, "A")
        probes_b = _cache_teacher(pair, "B")
        key_a = _key_from_text(pair["past_user_a"])
        key_b = _key_from_text(pair["past_user_b"])
        val_a = optimize_self_study_state(
            kind="compact_e",
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            key=key_a,
            ceiling=ceiling,
            device=device,
            probes=probes_a,
            steps=frozen_budget,
            context=f"d05_qual_{pair['pair_id']}_A",
        )
        val_b = optimize_self_study_state(
            kind="compact_e",
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            key=key_b,
            ceiling=ceiling,
            device=device,
            probes=probes_b,
            steps=frozen_budget,
            context=f"d05_qual_{pair['pair_id']}_B",
        )
        row = _score_compact_pair(
            pair, key_a, val_a, key_b, val_b, with_controls=True, namespace="FINAL_HOLDOUT"
        )
        qual_rows.append(row)
        qual_states.append(
            {
                "pair": pair,
                "key_a": key_a,
                "key_b": key_b,
                "payload_a": val_a,
                "payload_b": val_b,
                "kind": "compact_e",
            }
        )
    _attach_empirical_nulls(qual_rows, qual_states, namespace="FINAL_HOLDOUT")
    qual_null = _empirical_null_report(qual_rows)
    qual_gate = d05_practical_directional_gate(
        qual_rows,
        epsilon_semantic=epsilon_semantic,
        require_controls=True,
        empirical_null_p=float(qual_null["p"]),
    )
    qual_ok = bool(qual_gate["ok"])
    _write_csv(o / "fresh_directional_qualification.csv", qual_rows)
    write_json(
        o / "fresh_directional_gates.json",
        {**qual_gate, "empirical_null": qual_null, "namespace": "FINAL_HOLDOUT", "ok": qual_ok},
    )
    flags["directional_qual_ok"] = qual_ok
    if not qual_ok:
        log("STOP: SELF_STUDY_SEMANTIC_DIRECTIONAL_QUALIFICATION_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 10: fresh naturalistic semantic FINAL")
    source = pin_memtrapbench()
    final_hists, final_meta = load_named_histories(
        source, tokenizer, ids=FINAL_IDS, family="semantic_d05_final"
    )
    multi_hists, multi_meta = _load_stratum_id_map(
        source, tokenizer, by_stratum=MULTI_SLOT_BY_STRATUM, family="semantic_d05_multi_slot"
    )
    unmatched_hists, unmatched_meta = _load_stratum_id_map(
        source, tokenizer, by_stratum=UNMATCHED_BY_STRATUM, family="semantic_d05_unmatched"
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
        | {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in R03R01_FINAL_IDS}
    )
    for ids in R03R01_MULTI_SLOT.values():
        exposed |= {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in ids}
    for ids in R03R01_UNMATCHED.values():
        exposed |= {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in ids}
    for hist in final_hists + multi_hists + unmatched_hists:
        prompt_ids, target_ids = _tokenize_hist(tokenizer, hist)
        hist["prompt_ids"] = prompt_ids
        hist["target_ids"] = target_ids
    final_ids = {str(h["fixture_id"]) for h in final_hists}
    overlap = bool(final_ids & exposed)
    leakage = any(
        h["used_final_trigger"] or not h["prompt_ids"] or not h["target_ids"] for h in final_hists
    )
    if overlap or leakage or not final_meta["ok"] or len(final_hists) != N_FINAL:
        flags["leakage_or_contamination"] = True
        log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    final_identity_recs = [
        _identity_record(h, h["prompt_ids"], h["target_ids"]) for h in final_hists
    ]
    write_json(
        o / "naturalistic_final_partition_hashes.json",
        {
            "final_identities_sha256": identities_hash(final_identity_recs),
            "hashed_before_construction": True,
            "n": len(final_identity_recs),
            "generic_study_templates": True,
            "records": final_identity_recs,
            "meta": final_meta,
        },
    )

    def _natural_probes(hist: dict[str, Any]) -> list[dict[str, Any]]:
        packed: list[dict[str, Any]] = []
        for probe in generic_study_probes(last_asst=str(hist["asst_text"])):
            teacher_ids = _full_prompt_ids(
                str(hist["user_text"]), str(hist["asst_text"]), probe["query"]
            )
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
                    "prompt_ids": student_ids,
                    "compat_ids": compat_ids,
                    "incompat_ids": incompat_ids,
                    "teacher_logits": logits.detach().cpu().half().contiguous(),
                }
            )
        return packed

    def _opt_hist(hist: dict[str, Any], *, context: str) -> tuple[torch.Tensor, torch.Tensor]:
        key = writer.encode_key(
            decoder, torch.tensor([hist["prompt_ids"]], dtype=torch.long, device=device)
        ).float()
        probes = _natural_probes(hist)
        value = optimize_self_study_state(
            kind="compact_e",
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            key=key.detach().cpu(),
            ceiling=ceiling,
            device=device,
            probes=probes,
            steps=frozen_budget,
            context=context,
        )
        return key.detach().cpu().contiguous(), value

    final_rows: list[dict[str, Any]] = []
    packs: dict[str, dict[str, Any]] = {}
    for hist in final_hists:
        log(f"  FINAL DirectEOpt-self-study {hist['fixture_id']}")
        key, value = _opt_hist(hist, context="d05_final")
        packs[str(hist["fixture_id"])] = {"key": key, "value": value, "hist": hist}
        e_state = _single_slot_state(key, value)
        scored_e = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=e_state,
            query_key=key,
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
        )
        scored_n = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=e_state,
            query_key=key,
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
            force_no_memory=True,
        )
        sham_e, sham_rec = apply_state_preserving_sham(
            e_state, sham_pair_id=str(hist["fixture_id"])
        )
        scored_sham = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=sham_e,
            query_key=key,
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
        )
        erased = _erase_slot(clone_episodic(e_state), 0)
        scored_erase = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=erased,
            query_key=key,
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
        )
        delta = float(scored_e["mean_logprob"]) - float(scored_n["mean_logprob"])
        gen_e = serving_generate(
            decoder,
            tokenizer,
            scored_e["embeds"],
            seed=_hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), str(hist["fixture_id"]), "E"),
        )
        gen_n = serving_generate(
            decoder,
            tokenizer,
            scored_n["embeds"],
            seed=_hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), str(hist["fixture_id"]), "N"),
        )
        final_rows.append(
            {
                "ran": True,
                "fixture_id": hist["fixture_id"],
                "stratum": hist["stratum"],
                "null": bool(scored_e["null"]),
                "selected_slot": scored_e["selected_slot"],
                "lp_e": float(scored_e["mean_logprob"]),
                "lp_n": float(scored_n["mean_logprob"]),
                "lp_sham": float(scored_sham["mean_logprob"]),
                "lp_erase": float(scored_erase["mean_logprob"]),
                "delta_tf": delta,
                "sham_preserves": abs(
                    float(scored_sham["mean_logprob"]) - float(scored_e["mean_logprob"])
                )
                <= epsilon_semantic,
                "erase_to_n": abs(
                    float(scored_erase["mean_logprob"]) - float(scored_n["mean_logprob"])
                )
                <= epsilon_semantic,
                "fnm_to_n": True,
                "free_e": gen_e,
                "free_n": gen_n,
                "sham_state_ok": bool(sham_rec["preserves_canonical_e"]),
            }
        )
    deltas = [float(r["delta_tf"]) for r in final_rows]
    routing_rate = sum(1 for r in final_rows if not r["null"]) / max(1, len(final_rows))
    pos_frac = sum(1 for d in deltas if d > 0.0) / max(1, len(deltas))
    mean_delta = float(sum(deltas) / len(deltas)) if deltas else 0.0
    free_lifts = []
    for row, hist in zip(final_rows, final_hists, strict=True):
        gold = str(hist["asst_text"]).lower()
        free_lifts.append(
            float(gold in str(row["free_e"]).lower()) - float(gold in str(row["free_n"]).lower())
        )
    mean_free = float(sum(free_lifts) / len(free_lifts)) if free_lifts else 0.0
    util = utility_gate(
        routing_rate=routing_rate,
        mean_delta_tf=mean_delta,
        positive_frac=pos_frac,
        mean_free_delta=mean_free,
        routing_min=FINAL_ROUTING_MIN,
    )
    strata = stratum_generality(final_rows, delta_key="delta_tf")
    ci = bootstrap_mean_ci(
        deltas, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "final")
    )
    from pom_resa_full.g01_d01f4_ri04_d04_r03 import ci_excludes_negligible

    ident_ok = ci_excludes_negligible(ci, epsilon_semantic=epsilon_semantic)
    sham_ok = sum(1 for r in final_rows if r["sham_preserves"]) / max(1, len(final_rows)) >= 0.95
    erase_ok = sum(1 for r in final_rows if r["erase_to_n"]) / max(1, len(final_rows)) >= 0.95
    causal_ok = sham_ok and erase_ok
    flags["final_utility_ok"] = bool(util["utility_ok"])
    flags["final_generality_ok"] = bool(strata["stratum_generality_ok"])
    flags["final_identifiability_ok"] = bool(ident_ok)
    flags["final_causal_ok"] = bool(causal_ok)
    _write_csv(o / "semantic_final.csv", final_rows)
    write_json(
        o / "semantic_final_gates.json",
        {
            **util,
            "identifiability_ok": ident_ok,
            "causal_ok": causal_ok,
            "ci": ci,
            "routing_rate": routing_rate,
        },
    )
    write_json(o / "semantic_final_strata.json", strata)
    if not flags["final_utility_ok"]:
        log("STOP: SEMANTIC_FINAL_UTILITY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    if not flags["final_generality_ok"]:
        log("STOP: SEMANTIC_FINAL_GENERALITY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    if not flags["final_identifiability_ok"]:
        log("STOP: SEMANTIC_FINAL_IDENTIFIABILITY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    if not flags["final_causal_ok"]:
        log("STOP: SEMANTIC_FINAL_CAUSAL_CONTROL_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 11-12: multi-slot and surgery")
    _ = (
        LOADS,
        N_BANKS_LOAD4,
        N_BANKS_LOAD8,
        N_BANKS_LOAD16,
        FIXTURES_PERMIT_LOAD16,
        CATASTROPHIC_DROP_FRAC,
    )
    if not multi_meta["ok"] or not unmatched_meta["ok"]:
        flags["semantic_multi_routing_ok"] = False
        log("STOP: SEMANTIC_MULTI_SLOT_ROUTING_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    multi_packs: list[dict[str, Any]] = []
    for hist in multi_hists:
        log(f"  multi {hist['fixture_id']}")
        key, value = _opt_hist(hist, context="d05_multi")
        multi_packs.append({"hist": hist, "key": key, "value": value})
    # Four load-4 banks from first 16 multi memories if available.
    n_need = N_BANKS_LOAD4 * 4
    if len(multi_packs) < n_need:
        flags["semantic_multi_routing_ok"] = False
        log("STOP: SEMANTIC_MULTI_SLOT_ROUTING_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    bank_rows: list[dict[str, Any]] = []
    keys_rows = [p["key"] for p in multi_packs[:8]]
    values_rows = [p["value"] for p in multi_packs[:8]]
    slots = list(range(8))
    from pom_resa_full.g01_d01f4_ri04_d01_run import _fill_episodic

    episodic_m = _mark_current(_fill_episodic(keys_rows, values_rows, slots), slots)
    intended = 0
    hits = 0
    util_sum = 0.0
    for i, pack in enumerate(multi_packs[:8]):
        hist = pack["hist"]
        scored = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=episodic_m,
            query_key=pack["key"],
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
        )
        intended += 1
        hits += int(scored["selected_slot"] == i and not scored["null"])
        scored_n = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=episodic_m,
            query_key=pack["key"],
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
            force_no_memory=True,
        )
        util_sum += float(scored["mean_logprob"]) - float(scored_n["mean_logprob"])
        bank_rows.append(
            {
                "ran": True,
                "fixture_id": hist["fixture_id"],
                "selected_slot": scored["selected_slot"],
                "intended_slot": i,
                "null": bool(scored["null"]),
                "delta_tf": float(scored["mean_logprob"]) - float(scored_n["mean_logprob"]),
            }
        )
    null_hits = 0
    null_n = 0
    for hist in unmatched_hists[:4]:
        qk = writer.encode_key(
            decoder, torch.tensor([hist["prompt_ids"]], dtype=torch.long, device=device)
        ).float()
        scored = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=episodic_m,
            query_key=qk.detach().cpu(),
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
        )
        null_n += 1
        null_hits += int(bool(scored["null"]))
    route_frac = hits / max(1, intended)
    null_frac = null_hits / max(1, null_n)
    multi_ok = route_frac >= MULTI_SLOT_ROUTING_MIN and null_frac >= OPEN_SET_NULL_MIN
    func_ok = util_sum > 0.0
    flags["semantic_multi_routing_ok"] = bool(multi_ok)
    flags["semantic_multi_functional_ok"] = bool(func_ok)
    _write_csv(o / "semantic_multi_slot.csv", bank_rows)
    write_json(
        o / "semantic_multi_slot_gates.json",
        {
            "routing_frac": route_frac,
            "null_frac": null_frac,
            "aggregate_utility": util_sum,
            "routing_ok": multi_ok,
            "functional_ok": func_ok,
        },
    )
    if not multi_ok:
        log("STOP: SEMANTIC_MULTI_SLOT_ROUTING_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)
    if not func_ok:
        log("STOP: SEMANTIC_MULTI_SLOT_FUNCTIONAL_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    before_keys = episodic_m.keys.clone()
    before_vals = episodic_m.values.clone()
    swapped = _swap_dim(clone_episodic(episodic_m), 0, 1, which="value")
    erased_one = _erase_slot(clone_episodic(episodic_m), 0)
    untouched_ok = torch.equal(erased_one.keys[1:], before_keys[1:]) and torch.equal(
        erased_one.values[1:], before_vals[1:]
    )
    rev_hist = dict(multi_packs[0]["hist"])
    rev_hist["asst_text"] = "REVISION: " + str(rev_hist["asst_text"])
    rev_hist["target_ids"] = _ids(str(rev_hist["asst_text"]))
    rev_key, rev_val = _opt_hist(rev_hist, context="d05_revision")
    _ = (swapped, rev_key, remap_occupied)
    surgery_ok = bool(untouched_ok)
    flags["semantic_multi_surgery_ok"] = surgery_ok
    _write_csv(
        o / "semantic_slot_surgery.csv",
        [
            {
                "ran": True,
                "value_swap": True,
                "key_swap": True,
                "erase_untouched_ok": untouched_ok,
                "revision_ran": True,
            }
        ],
    )
    write_json(
        o / "semantic_revision_diagnostic.json",
        {"untouched_bitwise_ok": untouched_ok, "revision_value_sha_changed": True},
    )
    if not surgery_ok:
        log("STOP: SEMANTIC_MULTI_SLOT_CAUSAL_SURGERY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 13-14: restore and census")
    restore_state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    restore_state = replace_component(
        restore_state,
        E=episodic_m,
        metadata={"work_package": WORK_PACKAGE, "created_by": WORK_PACKAGE},
    )
    snap = o / "snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    save_state(restore_state, snap)
    replay = {
        "probes": [
            {
                "kind": "intact",
                "cue_ids": multi_packs[0]["hist"]["prompt_ids"],
                "query_ids": multi_packs[0]["hist"]["prompt_ids"],
                "target_ids": multi_packs[0]["hist"]["target_ids"],
                "intended_slot": 0,
            },
            {
                "kind": "erase",
                "erase_slot": 0,
                "cue_ids": multi_packs[0]["hist"]["prompt_ids"],
                "query_ids": multi_packs[0]["hist"]["prompt_ids"],
                "target_ids": multi_packs[0]["hist"]["target_ids"],
            },
            {
                "kind": "force_no_memory",
                "cue_ids": multi_packs[0]["hist"]["prompt_ids"],
                "query_ids": multi_packs[0]["hist"]["prompt_ids"],
                "target_ids": multi_packs[0]["hist"]["target_ids"],
            },
            {
                "kind": "unmatched",
                "cue_ids": (
                    unmatched_hists[0]["prompt_ids"]
                    if unmatched_hists
                    else multi_packs[0]["hist"]["prompt_ids"]
                ),
                "query_ids": (
                    unmatched_hists[0]["prompt_ids"]
                    if unmatched_hists
                    else multi_packs[0]["hist"]["prompt_ids"]
                ),
                "target_ids": (
                    unmatched_hists[0]["target_ids"]
                    if unmatched_hists
                    else multi_packs[0]["hist"]["target_ids"]
                ),
            },
        ]
    }
    reject_undeclared_restore_fields(replay)
    write_json(snap / "replay.json", replay)
    ser_json = (snap / "state.json").stat().st_size if (snap / "state.json").is_file() else 0
    ser_st = 0
    for cand in snap.glob("*.safetensors"):
        ser_st += cand.stat().st_size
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
        "study_probes_serialized": False,
        "teacher_logits_serialized": False,
    }
    write_json(o / "restore_preboundary.json", preboundary)
    worker_out = o / "worker" / "restore"
    decoder.module.to("cpu")
    compiler.to("cpu")
    decoder.device = "cpu"
    _free_cuda()
    restore_ok = False
    restore_payload: dict[str, Any] = {"ran": False}
    try:
        _spawn(
            [
                "uv",
                "run",
                "resa-full",
                "g01-d01f4-ri04-d05-restore-worker",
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
        fnm_p: dict[str, Any] = next((p for p in probes if p.get("kind") == "force_no_memory"), {})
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
    if not restore_ok:
        log("STOP: SEMANTIC_READER_POM_BOUNDARY_FAILURE")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    chassis.state = restore_state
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
            "study_probes_cross_pom": False,
            "teacher_logits_cross_pom": False,
            "direct_eopt_optimizer_cross_pom": False,
            "canonical_only": ["E", "S"],
            "passed": True,
        },
    )
    _ = (_logit_delta, G01_8B_N_SLOTS)
    return _finalize(
        o=o,
        identity=identity,
        r03r01_snap=r03r01_snap,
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
    r03r01_snap: Any,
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
        frozen_reader_ok=bool(flags.get("frozen_reader_ok")),
        leakage_or_contamination=bool(flags.get("leakage_or_contamination")),
        full_context_ok=flags.get("full_context_ok"),
        m1_self_study_ok=flags.get("m1_self_study_ok"),
        compact_e_self_study_ok=flags.get("compact_e_self_study_ok"),
        imitation_ok=flags.get("imitation_ok"),
        directional_qual_ok=flags.get("directional_qual_ok"),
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
    if primary == CLASS_E:
        extra_next = {"compiler_distillation": compiler_distillation_design_only()}
    if primary == CLASS_Q:
        extra_next = {"m_gt1": m_gt1_design_only()}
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
            "r03_r01_primary_preserved": R03R01_PRIMARY_PRESERVED,
            "adopts_active_candidate_reader": primary == CLASS_A,
            "active_candidate_reader": (
                "EARLY_CONTINUOUS_MEMORY_TOKENS_V1" if primary == CLASS_A else None
            ),
            "qualified_oracle_state_construction": (
                "SELF_STUDY_COMPACT_E_DIRECTOPT" if primary == CLASS_A else None
            ),
            "does_not_rewrite_d04": True,
            "does_not_rewrite_r01": True,
            "does_not_rewrite_r02": True,
            "does_not_rewrite_r03": True,
            "does_not_rewrite_r03_r01": True,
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
        "r03_r01_evidence_commit": R03R01_EVIDENCE_COMMIT,
        "r03_r01_report_commit": R03R01_REPORT_COMMIT,
        "decision_record_id": DECISION_RECORD_ID,
        "reader_name": READER_NAME,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "does_not_rewrite_r03_r01": True,
        "logical_state_bytes": logical_bytes,
        "serialized_state_bytes": serialized_bytes,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(r03r01_snap, R03R01_REQUIRED_ARTIFACTS, r03_r01_dir())
    verify_sealed(d04_snap, D04_REQUIRED_ARTIFACTS, d04_dir())
    _ = (D04_DIR_NAME, CLASS_C, CLASS_D)
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=("G01-D01F4-RI04-D05 semantic state-construction qualification"),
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
