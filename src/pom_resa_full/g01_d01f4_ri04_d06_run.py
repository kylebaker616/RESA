"""Executable body of G01-D01F4-RI04-D06.

Direct M=1 construction localization only. Does not load a compiler, optimize
E, persist tokens, train a writer, or open D05 FINAL_HOLDOUT.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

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
    teacher_forced_nll_from_embeds,
)
from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_WEIGHT_DECAY,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_NORM_CEILING,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    GEOMETRY_DIAG_SEED_OFFSET,
    LAMBDA_AGNOSTIC,
    LAMBDA_DELTA,
    LAMBDA_KL,
    LAMBDA_PREF,
    MAX_OBJ0_STEPS,
    N_CONSTRUCTION_PROBES,
    N_DIRECTION_PAIRS,
    N_PERM_TEST,
    N_STUDY_PROBES,
    OBJ0_C1_STEPS,
    OBJ0_C2_STEPS,
    OBJ0_C3_STEPS,
    OBJ1_STEPS,
    ONE_STATE_PER_HISTORY,
    PERM_TEST_SEED_OFFSET,
    RANDOM_TOKEN_SEED_OFFSET,
    SELECTED_M,
    SELF_STUDY_LR,
    SHUFFLED_REAL_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    construction_probes_for_side,
    development_directional_pairs,
    family_unrelated_sources,
    freeze_generator_registration,
    local_final_probes_for_side,
    pair_identity_material,
    probes_for_step,
    study_probes_for_side,
    study_template_material,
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
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import directional_pair_ok
from pom_resa_full.g01_d01f4_ri04_d05 import frozen_pair_permutation
from pom_resa_full.g01_d01f4_ri04_d06 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
    D05_EVIDENCE_COMMIT,
    D05_PRIMARY_PRESERVED,
    D05_REPORT_COMMIT,
    D05_REQUIRED_ARTIFACTS,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_d06_provenance,
    assert_firewalls,
    assert_m_is_one,
    assert_no_checkpoint_beyond_640,
    assert_norm_ceiling,
    audit_d05_loss,
    c2_authorized,
    c3_authorized,
    classify_primary,
    d05_dir,
    d05_direct_m1_source_sha256,
    freeze_obj0_registration,
    freeze_obj1_registration,
    full_context_gate,
    full_context_pair_ok,
    identities_hash,
    localize_failed_obj0,
    next_stage_for,
    not_reached,
    obj1_authorized_from_c2_plateau,
    out_dir,
    paired_permutation_p,
    practical_dev_gate,
    skip_row,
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


def _write_placeholders(o: Path, reason: str) -> None:
    placeholder = skip_row(reason)
    csv_names = (
        "full_context_regression.csv",
        "obj0_c160.csv",
        "obj0_c320.csv",
        "obj0_c640.csv",
        "obj1_c320.csv",
        "local_final_results.csv",
        "empirical_control_diagnostics.csv",
    )
    json_names = (
        "d06_fixture_manifest.json",
        "d06_partition_hashes.json",
        "full_context_regression_gates.json",
        "obj0_registration.json",
        "obj0_c160_summary.json",
        "obj0_c320_summary.json",
        "obj0_c640_summary.json",
        "convergence_diagnostics.json",
        "study_vs_dev_generalization.json",
        "ab_asymmetry_analysis.json",
        "token_geometry_diagnostics.json",
        "obj1_registration.json",
        "obj1_c320_summary.json",
        "selected_construction_procedure.json",
        "local_final_gates.json",
        "empirical_control_permutation_test.json",
    )
    for name in csv_names:
        if not (o / name).is_file():
            _write_csv(o / name, [placeholder])
    for name in json_names:
        if not (o / name).is_file():
            write_json(o / name, not_reached(reason))


def _init_m1(*, device: torch.device) -> tuple[nn.Parameter, torch.optim.Adam]:
    param = nn.Parameter(torch.zeros(1, QWEN3_8B_HIDDEN, device=device))
    assert_m_is_one(int(param.shape[0]))
    opt = torch.optim.Adam([param], lr=SELF_STUDY_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
    return param, opt


def _obj0_step_loss(
    *,
    decoder: Any,
    scaffold: Any,
    param: nn.Parameter,
    ceiling: float,
    probes: list[dict[str, Any]],
    step: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    losses: list[torch.Tensor] = []
    kl_acc = 0.0
    pref_acc = 0.0
    agn_acc = 0.0
    n_kl = 0
    n_pref = 0
    n_agn = 0
    for probe_i in probes_for_step(step):
        probe = probes[int(probe_i)]
        if str(probe.get("namespace")) in {"DEV_HOLDOUT", "LOCAL_FINAL_HOLDOUT", "FINAL_HOLDOUT"}:
            raise InvalidConfigError("holdout probe entered OBJ0 optimization")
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
        teacher_logits = probe["teacher_logits"].to(
            device=decoder.device, dtype=student_logits.dtype
        )
        kl = _kl_full_vocab(student_logits, teacher_logits.detach())
        namespace = str(probe.get("namespace") or "STUDY")
        if namespace == "CONTEXT_AGNOSTIC":
            losses.append(float(LAMBDA_AGNOSTIC) * kl)
            agn_acc += float(kl.detach().item())
            n_agn += 1
        else:
            nll_c = teacher_forced_nll_from_embeds(
                decoder, embeds, probe["compat_ids"], allow_grad=True
            )
            nll_i = teacher_forced_nll_from_embeds(
                decoder, embeds, probe["incompat_ids"], allow_grad=True
            )
            losses.append(float(LAMBDA_KL) * kl + float(LAMBDA_PREF) * (nll_c - nll_i))
            kl_acc += float(kl.detach().item())
            pref_acc += float((nll_c - nll_i).detach().item())
            n_kl += 1
            n_pref += 1
    loss = torch.stack(losses).mean()
    parts = {
        "loss": float(loss.detach().item()),
        "kl": (kl_acc / n_kl) if n_kl else 0.0,
        "pref": (pref_acc / n_pref) if n_pref else 0.0,
        "agnostic": (agn_acc / n_agn) if n_agn else 0.0,
    }
    return loss, parts


def continue_obj0(
    *,
    param: nn.Parameter,
    opt: torch.optim.Adam,
    decoder: Any,
    scaffold: Any,
    ceiling: float,
    probes: list[dict[str, Any]],
    start_step: int,
    n_steps: int,
    context: str,
) -> dict[str, Any]:
    end_step = int(start_step) + int(n_steps)
    assert_no_checkpoint_beyond_640(end_step)
    losses: list[float] = []
    grad_norms: list[float] = []
    update_norms: list[float] = []
    last_parts: dict[str, float] = {"loss": 0.0, "kl": 0.0, "pref": 0.0, "agnostic": 0.0}
    for step in range(int(start_step), end_step):
        opt.zero_grad(set_to_none=True)
        before = param.detach().clone()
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
        update_norm = float((param.detach() - before).float().norm().item())
        losses.append(float(parts["loss"]))
        grad_norms.append(grad_norm)
        update_norms.append(update_norm)
        last_parts = parts
    window = losses[-20:] if losses else [0.0]
    slope = 0.0
    if len(window) >= 2:
        xs = list(range(len(window)))
        mean_x = sum(xs) / len(xs)
        mean_y = sum(window) / len(window)
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, window, strict=True))
        den = sum((x - mean_x) ** 2 for x in xs)
        slope = num / den if den else 0.0
    return {
        "start_step": int(start_step),
        "end_step": end_step,
        "n_steps": int(n_steps),
        "last_loss": last_parts["loss"],
        "last_kl": last_parts["kl"],
        "last_pref": last_parts["pref"],
        "last_agnostic": last_parts["agnostic"],
        "mean_grad_l2": sum(grad_norms) / max(1, len(grad_norms)),
        "last_grad_l2": grad_norms[-1] if grad_norms else 0.0,
        "mean_update_norm": sum(update_norms) / max(1, len(update_norms)),
        "last_update_norm": update_norms[-1] if update_norms else 0.0,
        "loss_slope_final_window": slope,
        "window_n": len(window),
        "restarted_from_zero": False,
    }


def _obj1_step_loss(
    *,
    decoder: Any,
    scaffold: Any,
    param: nn.Parameter,
    ceiling: float,
    probes: list[dict[str, Any]],
    step: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for probe_i in probes_for_step(step):
        probe = probes[int(probe_i)]
        namespace = str(probe.get("namespace") or "STUDY")
        if namespace in {"DEV_HOLDOUT", "LOCAL_FINAL_HOLDOUT", "FINAL_HOLDOUT"}:
            raise InvalidConfigError("holdout probe entered OBJ1 optimization")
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
        teacher_logits = probe["teacher_logits"].to(
            device=decoder.device, dtype=student_logits.dtype
        )
        kl = _kl_full_vocab(student_logits, teacher_logits.detach())
        if namespace == "CONTEXT_AGNOSTIC":
            losses.append(float(LAMBDA_AGNOSTIC) * kl)
            continue
        nll_c = teacher_forced_nll_from_embeds(
            decoder, embeds, probe["compat_ids"], allow_grad=True
        )
        nll_i = teacher_forced_nll_from_embeds(
            decoder, embeds, probe["incompat_ids"], allow_grad=True
        )
        pref = nll_c - nll_i
        margin_s = nll_i - nll_c
        margin_n = probe["margin_n"]
        margin_t = probe["margin_t"]
        if not bool(probe.get("margins_detached")):
            raise InvalidConfigError("OBJ1 no-memory/teacher margins must be detached")
        delta_s = margin_s - margin_n
        delta_t = margin_t - margin_n
        l_delta = torch.nn.functional.smooth_l1_loss(delta_s, delta_t)
        losses.append(
            float(LAMBDA_KL) * kl + float(LAMBDA_PREF) * pref + float(LAMBDA_DELTA) * l_delta
        )
    return torch.stack(losses).mean()


def train_obj1(
    *,
    decoder: Any,
    scaffold: Any,
    ceiling: float,
    probes: list[dict[str, Any]],
    steps: int,
    context: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if int(steps) != int(OBJ1_STEPS):
        raise InvalidConfigError("OBJ1 budget is fixed at 320 steps")
    param, opt = _init_m1(device=torch.device(decoder.device))
    last_loss = 0.0
    grad_norms: list[float] = []
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        loss = _obj1_step_loss(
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
        grad_norms.append(float(grad.detach().float().norm().item()) if grad is not None else 0.0)
        torch.nn.utils.clip_grad_norm_([param], DIRECT_EOPT_GRAD_CLIP)
        opt.step()
        last_loss = float(loss.detach().item())
    out = param.detach().cpu().contiguous()
    return out, {
        "steps": int(steps),
        "last_loss": last_loss,
        "mean_grad_l2": sum(grad_norms) / max(1, len(grad_norms)),
        "last_grad_l2": grad_norms[-1] if grad_norms else 0.0,
        "lambda_delta": LAMBDA_DELTA,
        "fresh_zero_init": True,
    }


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    va = a.detach().float().reshape(-1)
    vb = b.detach().float().reshape(-1)
    na = float(va.norm().item())
    nb = float(vb.norm().item())
    if na < 1.0e-12 or nb < 1.0e-12:
        return None
    return float(torch.dot(va, vb).item() / (na * nb))


def run_g01_d01f4_ri04_d06(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_d06_provenance()
    assert_firewalls()
    d05_snap = snapshot_dir_artifacts(
        d05_dir(),
        D05_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D05_PRIMARY_PRESERVED,
    )

    o = out_dir()
    o.mkdir(parents=True, exist_ok=True)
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
    write_json(
        o / "decision_record_pin.json",
        {
            "decision_record_id": DECISION_RECORD_ID,
            "relpath": DECISION_RECORD_RELPATH,
            "sha256": sha256_file(dr_path),
            "inspected_occupied_ids": list(INSPECTED_DR_IDS),
            "026_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )
    loss_audit = audit_d05_loss()
    write_json(o / "d05_loss_audit.json", loss_audit)
    write_json(o / "obj0_registration.json", freeze_obj0_registration())

    d03_path = artifacts_dir() / RI04_D03_DIR_NAME
    p2048 = d03_path / D03_COMPILER_V_2048_NAME
    compiler_sha = sha256_file(p2048) if p2048.is_file() else ""
    if compiler_sha and compiler_sha != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("frozen compiler SHA-256 drifted")

    flags: dict[str, Any] = {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "full_context_ok": None,
        "obj0_selected": None,
        "obj1_redundant": False,
        "obj1_ran": False,
        "obj1_ok": None,
        "budget_insufficient": None,
        "not_localized": None,
        "local_final_ok": None,
    }
    epsilon_semantic = float(FROZEN_EPSILON_SEMANTIC)

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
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
            "does_not_rescore_d05_as_pass": True,
            "does_not_open_d05_final_holdout": True,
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
        "d05_direct_m1_self_study": d05_direct_m1_source_sha256(),
        "d03_v_n2048_compiler_unloaded": compiler_sha,
        "d06_obj0_loss": sha256_file(repo_root() / "src/pom_resa_full/g01_d01f4_ri04_d06_run.py"),
    }
    write_json(
        o / "provenance.json",
        {
            **identity,
            "source_and_checkpoint_sha256": src_hashes,
            "n8192_not_loaded": True,
            "compiler_not_instantiated": True,
            "canonical_e_not_optimized": True,
            "frozen_tau": float(FROZEN_TAU),
            "epsilon_semantic": epsilon_semantic,
            "norm_ceiling": float(ceiling),
            "qwen_pin": {
                "model_id": identity["qwen_model_id"],
                "revision": identity["qwen_revision"],
                "tokenizer_revision": identity["tokenizer_revision"],
            },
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

    log("TASK 1: freeze fresh D06 directional pairs")
    dev_pairs = list(development_directional_pairs())
    if len(dev_pairs) != N_DIRECTION_PAIRS:
        flags["leakage_or_contamination"] = True
    probe_manifest = [study_template_material(p) for p in dev_pairs]
    write_json(
        o / "d06_fixture_manifest.json",
        {
            "n_pairs": len(dev_pairs),
            "hashed_before_scoring": True,
            "identities_sha256": identities_hash([pair_identity_material(p) for p in dev_pairs]),
            "pairs": [pair_identity_material(p) for p in dev_pairs],
            "q_final_excluded_from_construction": True,
            "one_state_per_history": ONE_STATE_PER_HISTORY,
            "n_study_probes": N_STUDY_PROBES,
            "local_final_unopened": True,
        },
    )
    write_json(
        o / "d06_partition_hashes.json",
        {
            "histories_sha256": identities_hash([pair_identity_material(p) for p in dev_pairs]),
            "study_templates_sha256": identities_hash(probe_manifest),
            "dev_probes_sha256": identities_hash(
                [{"pair_id": p["pair_id"], "kind": "DEV_HOLDOUT"} for p in probe_manifest]
            ),
            "local_final_probes_sha256": identities_hash(
                [{"pair_id": p["pair_id"], "kind": "LOCAL_FINAL"} for p in probe_manifest]
            ),
            "semantic_targets_sha256": identities_hash(
                [{"a": p["target_a"], "b": p["target_b"]} for p in dev_pairs]
            ),
            "hashed_before_scoring": True,
            "disjoint_from_prior_semantic_sets": True,
        },
    )
    if flags["leakage_or_contamination"]:
        log("STOP: INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION")
        return _stop(decoder=decoder, cfg=cfg)

    log("TASK 2: full-context teacher regression ceiling")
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
        log(f"  teacher {pair['pair_id']} T_A={rec['t_a']:.4f} T_B={rec['t_b']:.4f} ok={rec['ok']}")
    fc_gate = full_context_gate(fc_rows, epsilon_semantic=epsilon_semantic)
    _write_csv(o / "full_context_regression.csv", fc_rows)
    write_json(o / "full_context_regression_gates.json", fc_gate)
    flags["full_context_ok"] = bool(fc_gate["ok"])
    log(f"TASK 2 full-context frac={fc_gate['frac']:.4f} ok={fc_gate['ok']}")
    if not flags["full_context_ok"]:
        flags["frozen_reader_ok"] = True
        log("STOP: D06_FULL_CONTEXT_REGRESSION_FAILURE")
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
            nm_prefix = assemble_inputs_embeds(
                decoder, scaffold, None, student_ids, include_memory=False, ceiling=ceiling
            )
            nll_n_c = teacher_forced_nll_from_embeds(
                decoder, nm_prefix, compat_ids, allow_grad=False
            )
            nll_n_i = teacher_forced_nll_from_embeds(
                decoder, nm_prefix, incompat_ids, allow_grad=False
            )
            nll_t_c = teacher_forced_nll_from_embeds(
                decoder, teacher_prefix, compat_ids, allow_grad=False
            )
            nll_t_i = teacher_forced_nll_from_embeds(
                decoder, teacher_prefix, incompat_ids, allow_grad=False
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
                    "margin_n": (nll_n_i - nll_n_c).detach(),
                    "margin_t": (nll_t_i - nll_t_c).detach(),
                    "margins_detached": True,
                    "q_final_used": False,
                    "dev_holdout_used": False,
                    "local_final_used": False,
                }
            )
        teacher_cache[cache_key] = packed
        return packed

    def _axis(pair: dict[str, Any], namespace: str) -> list[dict[str, str]]:
        if namespace == "STUDY":
            pa = study_probes_for_side(pair, side="A")
            pb = study_probes_for_side(pair, side="B")
        elif namespace == "DEV_HOLDOUT":
            from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
                dev_holdout_probes_for_side,
            )

            pa = dev_holdout_probes_for_side(pair, side="A")
            pb = dev_holdout_probes_for_side(pair, side="B")
        elif namespace == "LOCAL_FINAL_HOLDOUT":
            pa = local_final_probes_for_side(pair, side="A")
            pb = local_final_probes_for_side(pair, side="B")
        else:
            raise InvalidConfigError(f"unregistered namespace {namespace}")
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

    def _study_kl(payload: torch.Tensor, probes: list[dict[str, Any]]) -> list[float]:
        bound = bound_row_l2(payload if payload.ndim == 2 else payload.unsqueeze(0), ceiling)
        vals: list[float] = []
        for probe in probes:
            if str(probe.get("namespace")) != "STUDY":
                continue
            embeds = assemble_inputs_embeds(
                decoder,
                scaffold,
                bound,
                probe["prompt_ids"],
                include_memory=True,
                ceiling=ceiling,
            )
            student = teacher_forced_logits_from_embeds(
                decoder, embeds, probe["compat_ids"], allow_grad=False
            )
            teacher = probe["teacher_logits"].to(device=device, dtype=student.dtype)
            vals.append(float(_kl_full_vocab(student, teacher).item()))
        return vals

    def _agnostic_kl(payload: torch.Tensor, probes: list[dict[str, Any]]) -> list[float]:
        bound = bound_row_l2(payload if payload.ndim == 2 else payload.unsqueeze(0), ceiling)
        vals: list[float] = []
        for probe in probes:
            if str(probe.get("namespace")) != "CONTEXT_AGNOSTIC":
                continue
            embeds = assemble_inputs_embeds(
                decoder,
                scaffold,
                bound,
                probe["prompt_ids"],
                include_memory=True,
                ceiling=ceiling,
            )
            student = teacher_forced_logits_from_embeds(
                decoder, embeds, probe["compat_ids"], allow_grad=False
            )
            teacher = probe["teacher_logits"].to(device=device, dtype=student.dtype)
            vals.append(float(_kl_full_vocab(student, teacher).item()))
        return vals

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
        prompt_ids = _prompt_ids(pair["q_final"])
        embeds = assemble_inputs_embeds(
            decoder, scaffold, bound, prompt_ids, include_memory=True, ceiling=ceiling
        )
        mem_idx = len(scaffold.memory_prefix_ids)
        early_l2 = None
        late_l2 = None
        attn_note = "sdpa_attentions_unavailable"
        with torch.no_grad():
            attn = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
            outputs = decoder.module(
                inputs_embeds=embeds.to(device=device),
                attention_mask=attn,
                use_cache=False,
                output_hidden_states=True,
            )
            hs = getattr(outputs, "hidden_states", None)
            if hs:
                early_l2 = float(hs[1][0, mem_idx].float().norm().item())
                late_l2 = float(hs[-1][0, mem_idx].float().norm().item())
        return {
            "pair_id": pair["pair_id"],
            "side": side,
            "raw_prebound_l2": raw_l2,
            "post_bound_l2": post_l2,
            "fraction_clipped": 1.0 if clipped else 0.0,
            "clipping_magnitude": clip_mag,
            "cosine_to_init": _cosine(raw_2d, torch.zeros_like(raw_2d)),
            "early_layer_l2_at_memory": early_l2,
            "late_layer_l2_at_memory": late_l2,
            "attention_diagnostic": attn_note,
            "does_not_change_norm_ceiling": True,
        }

    opt_states: dict[tuple[str, str], dict[str, Any]] = {}

    def _ensure_obj0_init(pair: dict[str, Any], side: str) -> dict[str, Any]:
        key = (str(pair["pair_id"]), side)
        state = opt_states.get(key)
        if state is None:
            param, opt = _init_m1(device=device)
            state = {"param": param, "opt": opt, "steps": 0, "probes": _cache_teacher(pair, side)}
            opt_states[key] = state
        return state

    def _advance_pair(pair: dict[str, Any], target_steps: int) -> dict[str, Any]:
        assert_no_checkpoint_beyond_640(target_steps)
        diagnostics: dict[str, Any] = {}
        for side in ("A", "B"):
            st = _ensure_obj0_init(pair, side)
            start = int(st["steps"])
            n_more = int(target_steps) - start
            if n_more < 0:
                raise InvalidConfigError("OBJ0 checkpoint is not cumulative")
            if n_more == 0:
                diagnostics[side] = {"n_steps": 0, "restarted_from_zero": False}
                continue
            log(f"  OBJ0 {pair['pair_id']} {side} steps {start}->{target_steps}")
            diag = continue_obj0(
                param=st["param"],
                opt=st["opt"],
                decoder=decoder,
                scaffold=scaffold,
                ceiling=ceiling,
                probes=st["probes"],
                start_step=start,
                n_steps=n_more,
                context=f"d06_obj0_{pair['pair_id']}_{side}",
            )
            st["steps"] = int(target_steps)
            diagnostics[side] = diag
        return diagnostics

    def _tokens_for(pair: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        sa = _ensure_obj0_init(pair, "A")
        sb = _ensure_obj0_init(pair, "B")
        return sa["param"].detach(), sb["param"].detach()

    def _eval_checkpoint(pairs: list[dict[str, Any]], *, steps: int) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        study_rows: list[dict[str, Any]] = []
        geom: list[dict[str, Any]] = []
        study_kls: list[float] = []
        agn_kls: list[float] = []
        opt_diag: list[dict[str, Any]] = []
        for pair in pairs:
            log(f"  eval steps={steps} {pair['pair_id']}")
            tok_a, tok_b = _tokens_for(pair)
            row = _score_m1_pair(pair, tok_a, tok_b, namespace="DEV_HOLDOUT")
            row["steps"] = steps
            row["objective"] = "OBJ0"
            rows.append(row)
            srow = _score_m1_pair(pair, tok_a, tok_b, namespace="STUDY")
            srow["steps"] = steps
            study_rows.append(srow)
            pa = _ensure_obj0_init(pair, "A")["probes"]
            pb = _ensure_obj0_init(pair, "B")["probes"]
            study_kls.extend(_study_kl(tok_a, pa))
            study_kls.extend(_study_kl(tok_b, pb))
            agn_kls.extend(_agnostic_kl(tok_a, pa))
            agn_kls.extend(_agnostic_kl(tok_b, pb))
            geom.append(_geometry_one(tok_a, pair, "A"))
            geom.append(_geometry_one(tok_b, pair, "B"))
            geom[-2]["cosine_ab"] = _cosine(tok_a, tok_b)
            geom[-1]["cosine_ab"] = _cosine(tok_a, tok_b)
            opt_diag.append(
                {
                    "pair_id": pair["pair_id"],
                    "steps_a": _ensure_obj0_init(pair, "A")["steps"],
                    "steps_b": _ensure_obj0_init(pair, "B")["steps"],
                }
            )
        gate = practical_dev_gate(rows)
        mean_kl = sum(study_kls) / max(1, len(study_kls))
        med_kl = float(sorted(study_kls)[len(study_kls) // 2]) if study_kls else 0.0
        summary = {
            "ran": True,
            "steps": steps,
            "objective": "OBJ0",
            "n": len(rows),
            "dev_gate": gate,
            "movement_frac": gate["movement_frac"],
            "family": gate["family"],
            "ok": gate["ok"],
            "mean_m_a": sum(float(r["m_a"]) for r in rows) / max(1, len(rows)),
            "mean_m_b": sum(float(r["m_b"]) for r in rows) / max(1, len(rows)),
            "teacher_pref_agree_frac": sum(1 for r in rows if r.get("teacher_agree"))
            / max(1, len(rows)),
            "answer_correct_a_frac": sum(1 for r in rows if r.get("answer_correct_a"))
            / max(1, len(rows)),
            "answer_correct_b_frac": sum(1 for r in rows if r.get("answer_correct_b"))
            / max(1, len(rows)),
            "mean_study_kl": mean_kl,
            "median_study_kl": med_kl,
            "mean_agnostic_kl": sum(agn_kls) / max(1, len(agn_kls)),
            "study_teacher_pref_agree_frac": sum(1 for r in study_rows if r.get("teacher_agree"))
            / max(1, len(study_rows)),
            "study_movement_frac": sum(1 for r in study_rows if r.get("movement_ok"))
            / max(1, len(study_rows)),
            "mean_study_margin_a": (
                sum(float(r["m_a"]) for r in study_rows) / max(1, len(study_rows))
            ),
            "mean_study_margin_b": (
                sum(float(r["m_b"]) for r in study_rows) / max(1, len(study_rows))
            ),
            "geometry": {
                "mean_raw_l2": sum(float(g["raw_prebound_l2"]) for g in geom) / max(1, len(geom)),
                "mean_post_l2": sum(float(g["post_bound_l2"]) for g in geom) / max(1, len(geom)),
                "frac_clipped": sum(float(g["fraction_clipped"]) for g in geom) / max(1, len(geom)),
                "mean_clip_mag": sum(float(g["clipping_magnitude"]) for g in geom)
                / max(1, len(geom)),
            },
            "one_state_per_history": True,
        }
        return {
            "rows": rows,
            "study_rows": study_rows,
            "geometry": geom,
            "opt": opt_diag,
            "summary": summary,
        }

    if loss_audit["obj1_mathematically_identical_to_d05_preference"]:
        flags["obj1_redundant"] = True
        write_json(
            o / "obj1_registration.json",
            freeze_obj1_registration(authorized=False, reason="identical"),
        )
        log("STOP: M1_OBJECTIVE_CHALLENGER_REDUNDANT")
        return _stop(decoder=decoder, cfg=cfg)

    log("TASK 3-5: OBJ0 cumulative ladder")
    ckpt: dict[int, dict[str, Any]] = {}
    selected: dict[str, Any] | None = None
    extra_conv: dict[str, Any] = {}
    obj1_states: list[dict[str, Any]] = []
    obj1_eval: dict[str, Any] | None = None

    def _ab_panel(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"ran": False, "label": label}
        return {
            "ran": True,
            "label": label,
            "answer_correct_a": sum(1 for r in rows if r.get("answer_correct_a")),
            "answer_correct_b": sum(1 for r in rows if r.get("answer_correct_b")),
            "n": len(rows),
            "mean_m_a": sum(float(r["m_a"]) for r in rows) / len(rows),
            "mean_m_b": sum(float(r["m_b"]) for r in rows) / len(rows),
            "gap": (
                sum(1 for r in rows if r.get("answer_correct_a"))
                - sum(1 for r in rows if r.get("answer_correct_b"))
            )
            / len(rows),
        }

    def _write_progress_panels() -> None:
        write_json(
            o / "convergence_diagnostics.json",
            {
                "c1": ckpt.get(160, {}).get("summary"),
                "c2": ckpt.get(320, {}).get("summary"),
                "c3": ckpt.get(640, {}).get("summary"),
                "c2_authorization": c2_dec,
                "cumulative": True,
                "max_steps": MAX_OBJ0_STEPS,
                **extra_conv,
            },
        )
        write_json(
            o / "study_vs_dev_generalization.json",
            {
                "c160_study_kl": ckpt.get(160, {}).get("summary", {}).get("mean_study_kl"),
                "c320_study_kl": ckpt.get(320, {}).get("summary", {}).get("mean_study_kl"),
                "c640_study_kl": ckpt.get(640, {}).get("summary", {}).get("mean_study_kl"),
                "c160_dev_move": ckpt.get(160, {}).get("summary", {}).get("movement_frac"),
                "c320_dev_move": ckpt.get(320, {}).get("summary", {}).get("movement_frac"),
                "c640_dev_move": ckpt.get(640, {}).get("summary", {}).get("movement_frac"),
                "c160_study_pref": ckpt.get(160, {})
                .get("summary", {})
                .get("study_teacher_pref_agree_frac"),
                "c320_study_pref": ckpt.get(320, {})
                .get("summary", {})
                .get("study_teacher_pref_agree_frac"),
                "c640_study_pref": ckpt.get(640, {})
                .get("summary", {})
                .get("study_teacher_pref_agree_frac"),
                "c160_dev_pref": ckpt.get(160, {})
                .get("summary", {})
                .get("teacher_pref_agree_frac"),
                "c320_dev_pref": ckpt.get(320, {})
                .get("summary", {})
                .get("teacher_pref_agree_frac"),
                "c640_dev_pref": ckpt.get(640, {})
                .get("summary", {})
                .get("teacher_pref_agree_frac"),
            },
        )
        write_json(
            o / "ab_asymmetry_analysis.json",
            {
                "c160": _ab_panel("c160", ckpt.get(160, {}).get("rows", [])),
                "c320": _ab_panel("c320", ckpt.get(320, {}).get("rows", [])),
                "c640": _ab_panel("c640", ckpt.get(640, {}).get("rows", [])),
                "obj1": _ab_panel("obj1", obj1_eval["rows"] if obj1_eval else []),
            },
        )
        write_json(
            o / "token_geometry_diagnostics.json",
            {
                "c160": ckpt.get(160, {}).get("geometry"),
                "c320": ckpt.get(320, {}).get("geometry"),
                "c640": ckpt.get(640, {}).get("geometry"),
                "diagnostic_only": True,
                "does_not_change_norm_ceiling": True,
            },
        )

    log("OBJ0 C1=160")
    for pair in dev_pairs:
        _advance_pair(pair, OBJ0_C1_STEPS)
    ckpt[160] = _eval_checkpoint(dev_pairs, steps=160)
    _write_csv(o / "obj0_c160.csv", ckpt[160]["rows"])
    write_json(o / "obj0_c160_summary.json", ckpt[160]["summary"])
    c1_ok = bool(ckpt[160]["summary"]["ok"])
    c2_dec = c2_authorized(c1_gate_ok=c1_ok)
    if c1_ok:
        selected = {"objective": "OBJ0", "checkpoint": 160, "reason": "c1_passed_dev_gate"}
        log("C1 passed; skip C2/C3")
    else:
        log("C2 authorized")
        for pair in dev_pairs:
            _advance_pair(pair, OBJ0_C2_STEPS)
        ckpt[320] = _eval_checkpoint(dev_pairs, steps=320)
        _write_csv(o / "obj0_c320.csv", ckpt[320]["rows"])
        write_json(o / "obj0_c320_summary.json", ckpt[320]["summary"])
        c2_ok = bool(ckpt[320]["summary"]["ok"])
        if c2_ok:
            selected = {"objective": "OBJ0", "checkpoint": 320, "reason": "c2_passed_dev_gate"}
            log("C2 passed; skip C3")
        else:
            c3_dec = c3_authorized(
                c2_gate_ok=False,
                c1_movement_frac=float(ckpt[160]["summary"]["movement_frac"]),
                c2_movement_frac=float(ckpt[320]["summary"]["movement_frac"]),
                c1_mean_study_kl=float(ckpt[160]["summary"]["mean_study_kl"]),
                c2_mean_study_kl=float(ckpt[320]["summary"]["mean_study_kl"]),
            )
            if c3_dec["allowed"]:
                log("C3 authorized")
                for pair in dev_pairs:
                    _advance_pair(pair, OBJ0_C3_STEPS)
                ckpt[640] = _eval_checkpoint(dev_pairs, steps=640)
                _write_csv(o / "obj0_c640.csv", ckpt[640]["rows"])
                write_json(o / "obj0_c640_summary.json", ckpt[640]["summary"])
                if ckpt[640]["summary"]["ok"]:
                    selected = {
                        "objective": "OBJ0",
                        "checkpoint": 640,
                        "reason": "c3_passed_dev_gate",
                    }
                else:
                    loc = localize_failed_obj0(
                        study_pref_agree=float(
                            ckpt[640]["summary"]["study_teacher_pref_agree_frac"]
                        ),
                        c2_mean_study_kl=float(ckpt[320]["summary"]["mean_study_kl"]),
                        c3_mean_study_kl=float(ckpt[640]["summary"]["mean_study_kl"]),
                        c3_gate_ok=False,
                        c2_movement_frac=float(ckpt[320]["summary"]["movement_frac"]),
                        c3_movement_frac=float(ckpt[640]["summary"]["movement_frac"]),
                    )
                    extra_conv["c3_localization"] = loc
                    if loc["stop_class"] == CLASS_C:
                        flags["budget_insufficient"] = True
                        _write_progress_panels()
                        log("STOP: M1_OPTIMIZATION_BUDGET_INSUFFICIENT")
                        return _stop(decoder=decoder, cfg=cfg)
                    if loc["pattern"] == "GENERALIZATION_PLATEAU":
                        flags["obj0_selected"] = False
                    else:
                        flags["not_localized"] = True
                        _write_progress_panels()
                        log("STOP: M1_CONSTRUCTION_FAILURE_NOT_LOCALIZED")
                        return _stop(decoder=decoder, cfg=cfg)
            else:
                extra_conv["c2_plateau"] = c3_dec
                extra_conv["obj1_from_c2"] = True

    _write_progress_panels()
    open_obj1 = selected is None and flags.get("budget_insufficient") is not True
    if selected is None and open_obj1:
        if 320 in ckpt and 640 not in ckpt:
            c2_plat = obj1_authorized_from_c2_plateau(
                c3_decision=c3_authorized(
                    c2_gate_ok=False,
                    c1_movement_frac=float(ckpt[160]["summary"]["movement_frac"]),
                    c2_movement_frac=float(ckpt[320]["summary"]["movement_frac"]),
                    c1_mean_study_kl=float(ckpt[160]["summary"]["mean_study_kl"]),
                    c2_mean_study_kl=float(ckpt[320]["summary"]["mean_study_kl"]),
                )
            )
            open_obj1 = bool(c2_plat["allowed"])
        elif 640 in ckpt:
            open_obj1 = True
        else:
            open_obj1 = False

    if selected is None and open_obj1:
        log("TASK 7-8: OBJ1 memory-delta distillation")
        write_json(
            o / "obj1_registration.json",
            freeze_obj1_registration(authorized=True, reason="registered_plateau"),
        )
        flags["obj1_ran"] = True
        obj1_rows: list[dict[str, Any]] = []
        for pair in dev_pairs:
            log(f"  OBJ1 {pair['pair_id']}")
            probes_a = _cache_teacher(pair, "A")
            probes_b = _cache_teacher(pair, "B")
            tok_a, diag_a = train_obj1(
                decoder=decoder,
                scaffold=scaffold,
                ceiling=ceiling,
                probes=probes_a,
                steps=OBJ1_STEPS,
                context=f"d06_obj1_{pair['pair_id']}_A",
            )
            tok_b, diag_b = train_obj1(
                decoder=decoder,
                scaffold=scaffold,
                ceiling=ceiling,
                probes=probes_b,
                steps=OBJ1_STEPS,
                context=f"d06_obj1_{pair['pair_id']}_B",
            )
            row = _score_m1_pair(pair, tok_a, tok_b, namespace="DEV_HOLDOUT")
            row["steps"] = OBJ1_STEPS
            row["objective"] = "OBJ1"
            obj1_rows.append(row)
            obj1_states.append(
                {
                    "pair": pair,
                    "payload_a": tok_a,
                    "payload_b": tok_b,
                    "diag_a": diag_a,
                    "diag_b": diag_b,
                }
            )
        gate = practical_dev_gate(obj1_rows)
        obj1_eval = {
            "rows": obj1_rows,
            "summary": {
                "ran": True,
                "steps": OBJ1_STEPS,
                "objective": "OBJ1",
                "dev_gate": gate,
                "ok": gate["ok"],
                "movement_frac": gate["movement_frac"],
                "family": gate["family"],
                "mean_m_a": sum(float(r["m_a"]) for r in obj1_rows) / max(1, len(obj1_rows)),
                "mean_m_b": sum(float(r["m_b"]) for r in obj1_rows) / max(1, len(obj1_rows)),
                "teacher_pref_agree_frac": sum(1 for r in obj1_rows if r.get("teacher_agree"))
                / max(1, len(obj1_rows)),
                "answer_correct_a_frac": sum(1 for r in obj1_rows if r.get("answer_correct_a"))
                / max(1, len(obj1_rows)),
                "answer_correct_b_frac": sum(1 for r in obj1_rows if r.get("answer_correct_b"))
                / max(1, len(obj1_rows)),
            },
        }
        _write_csv(o / "obj1_c320.csv", obj1_rows)
        write_json(o / "obj1_c320_summary.json", obj1_eval["summary"])
        flags["obj1_ok"] = bool(gate["ok"])
        if gate["ok"]:
            selected = {"objective": "OBJ1", "checkpoint": 320, "reason": "obj1_passed_dev_gate"}
        else:
            _write_progress_panels()
            log("STOP: M1_DELTA_DISTILLATION_NOT_QUALIFIED")
            return _stop(decoder=decoder, cfg=cfg)
    else:
        write_json(
            o / "obj1_registration.json",
            freeze_obj1_registration(
                authorized=False,
                reason="obj0_selected_or_stop" if selected is not None else "obj1_not_authorized",
            ),
        )

    _write_progress_panels()

    if selected is None:
        flags["not_localized"] = True
        log("STOP: no construction candidate")
        return _stop(decoder=decoder, cfg=cfg)

    flags["obj0_selected"] = selected["objective"] == "OBJ0"
    write_json(
        o / "selected_construction_procedure.json",
        {
            **selected,
            "frozen": True,
            "local_final_did_not_select": True,
            "m": SELECTED_M,
            "norm_ceiling": float(ceiling),
            "lambda_kl": LAMBDA_KL,
            "lambda_pref": LAMBDA_PREF,
            "lambda_agnostic": LAMBDA_AGNOSTIC,
            "lambda_delta": LAMBDA_DELTA if selected["objective"] == "OBJ1" else None,
        },
    )

    log("TASK 9: LOCAL_FINAL_HOLDOUT")
    lf_rows: list[dict[str, Any]] = []
    candidate_states: list[dict[str, Any]] = []
    if selected["objective"] == "OBJ1":
        candidate_states = obj1_states
    else:
        for pair in dev_pairs:
            tok_a, tok_b = _tokens_for(pair)
            candidate_states.append({"pair": pair, "payload_a": tok_a, "payload_b": tok_b})
    for st in candidate_states:
        pair = st["pair"]
        row = _score_m1_pair(
            pair, st["payload_a"], st["payload_b"], namespace="LOCAL_FINAL_HOLDOUT"
        )
        row["objective"] = selected["objective"]
        row["checkpoint"] = selected["checkpoint"]
        row["same_state_as_dev"] = True
        lf_rows.append(row)
    lf_gate = practical_dev_gate(lf_rows)
    _write_csv(o / "local_final_results.csv", lf_rows)
    write_json(
        o / "local_final_gates.json",
        {
            **lf_gate,
            "teacher_pref_agree_frac": sum(1 for r in lf_rows if r.get("teacher_agree"))
            / max(1, len(lf_rows)),
            "answer_correct_a_frac": sum(1 for r in lf_rows if r.get("answer_correct_a"))
            / max(1, len(lf_rows)),
            "answer_correct_b_frac": sum(1 for r in lf_rows if r.get("answer_correct_b"))
            / max(1, len(lf_rows)),
            "mean_m_a": sum(float(r["m_a"]) for r in lf_rows) / max(1, len(lf_rows)),
            "mean_m_b": sum(float(r["m_b"]) for r in lf_rows) / max(1, len(lf_rows)),
            "absolute_crossing_frac": sum(1 for r in lf_rows if r.get("absolute_crossing"))
            / max(1, len(lf_rows)),
            "localization_check_only": True,
            "not_full_independent_confirmation": True,
        },
    )
    flags["local_final_ok"] = bool(lf_gate["ok"])
    if flags["local_final_ok"]:
        log("LOCAL_FINAL passed; construction development candidate")
    else:
        log("LOCAL_FINAL failed")

    log("TASK 10: empirical control diagnostics")
    perm = frozen_pair_permutation(
        len(candidate_states), seed_int=_hash_seed(str(SHUFFLED_REAL_SEED_OFFSET), "perm")
    )
    unrelated = family_unrelated_sources([s["pair"] for s in candidate_states])
    ctrl_rows: list[dict[str, Any]] = []
    primary_scores: list[float] = []
    null_scores: list[float] = []
    for i, st in enumerate(candidate_states):
        pair = st["pair"]
        items = _axis(pair, "DEV_HOLDOUT")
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
        sh = candidate_states[int(perm[i])]
        un = candidate_states[int(unrelated[i])]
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
        primary_scores.append(m_true)
        null_scores.append(m_null)
        ctrl_rows.append(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "m_true": m_true,
                "m_sham": 0.5 * ((c_sham_a - c_n) + (c_n - c_sham_b)),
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
    _write_csv(o / "empirical_control_diagnostics.csv", ctrl_rows)
    write_json(
        o / "empirical_control_permutation_test.json",
        {
            "ran": True,
            "empirical_null_from": ["SHUFFLED_REAL", "UNRELATED_REAL"],
            "random_is_diagnostic_not_gate": True,
            "perm_test": perm_test,
            "n_boot": BOOTSTRAP_N,
            "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
            "geometry_diag_seed_offset": GEOMETRY_DIAG_SEED_OFFSET,
            "no_post_hoc_gate": True,
        },
    )
    log("TASK 10 complete")
    return _stop(decoder=decoder, cfg=cfg)


def _finalize(
    *,
    o: Path,
    identity: dict[str, Any],
    d05_snap: Any,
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
        obj0_selected=flags.get("obj0_selected"),
        obj1_redundant=flags.get("obj1_redundant"),
        obj1_ran=flags.get("obj1_ran"),
        obj1_ok=flags.get("obj1_ok"),
        budget_insufficient=flags.get("budget_insufficient"),
        not_localized=flags.get("not_localized"),
        local_final_ok=flags.get("local_final_ok"),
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
            "does_not_rewrite_d05": True,
            "does_not_rescore_d05_as_pass": True,
            "class_a": CLASS_A,
            "class_b": CLASS_B,
            "class_c": CLASS_C,
            "class_d": CLASS_D,
            "class_e": CLASS_E,
            "class_f": CLASS_F,
            "class_g": CLASS_G,
            "class_h": CLASS_H,
            "class_i": CLASS_I,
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
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "tau": tau,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "d05_evidence_commit": D05_EVIDENCE_COMMIT,
        "d05_report_commit": D05_REPORT_COMMIT,
        "decision_record_id": DECISION_RECORD_ID,
        "reader_name": READER_NAME,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "does_not_rewrite_d05": True,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(d05_snap, D05_REQUIRED_ARTIFACTS, d05_dir())
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=("G01-D01F4-RI04-D06 direct M=1 semantic construction localization"),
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
