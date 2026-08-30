"""F08 evidence runner: MoNe-like F census, restore, E vs F, donor swap."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import PhaseFConfig, load_phase_c_config, load_phase_f_config
from pom_resa_full.errors import InvalidConfigError, RestoreMismatchError
from pom_resa_full.eval.fast_plastic import (
    continuation_diverges,
    empty_same_shape,
    f_logical_bytes,
    omit_field,
    random_same_shape,
)
from pom_resa_full.eval.oracle_payload import encode_value
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME, f04_checkpoint_dir
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f06_correction import fallback_checkpoint_dir
from pom_resa_full.interventions.restore import compare_logits, write_restore_snapshot
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import FastPlasticState
from pom_resa_full.state.serializer import load_state, save_state
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    ENTRY_KIND_ACCOUNTING,
    HARD_STOP_USD,
    ResourceLedger,
    accounting_spend_entry,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    FastDiffuseEpisode,
    FastOneshotEpisode,
    assert_f_dev_holdout_disjoint,
    cue_ids,
    iter_f_diffuse_episodes,
    iter_f_donor_pairs,
    iter_f_oneshot_episodes,
)

F08_REVIEW_DELTA_USD = 1.48
F08_REVIEW_CUMULATIVE_USD = 8.33
F07_REVIEW_USD = 6.85
F06_FALLBACK_HANDOFF_SHA256 = "7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f"
CENSUS_FIELDS = ("fast_weights", "momentum", "update_acc", "step_counter")


def apply_f08_billing_and_stage_d(ledger: ResourceLedger) -> dict[str, Any]:
    """Add +$1.48 reconciliation and Stage D $150 envelope. Hours unchanged."""
    hours_before = ledger.state.cumulative_accelerator_hours
    rental_before = ledger.state.cumulative_rental_usd
    quote = load_provider_quote()
    already = any(
        e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and abs(float(e.get("charged_usd", 0.0)) - F08_REVIEW_DELTA_USD) < 1e-9
        and e.get("work_package") == "F08"
        for e in ledger.state.entries
    )
    if not already:
        ledger.record(
            accounting_spend_entry(
                work_package="F08",
                description=(
                    "RunPod Pod allocation spend observed by user through F07 review = $8.33 "
                    f"cumulative (prior F06-C01 reconciliation ${F07_REVIEW_USD:.2f}; "
                    f"delta +${F08_REVIEW_DELTA_USD:.2f}). "
                    "This $1.48 may include F07 scientific time, tests, model/environment use, "
                    "idle allocation, and review/setup time. It is not apportioned across "
                    "individual experiments. Accelerator-active hours are preserved separately. "
                    "Stage D cumulative rental ceiling $150 is authorized for P-F08 and P-F09; "
                    "$200 hard stop unchanged. review_authorized remains false; Stage D "
                    "authorization covers spend past $100 up to $150. Subsequent F08/F09 "
                    "scientific charged_usd stays pending_user_observed_billing until another "
                    "user-observed total is supplied."
                ),
                provider=quote.name,
                gpu_name=quote.gpu_name,
                quoted_usd_per_hour=quote.quoted_usd_per_hour,
                charged_usd=F08_REVIEW_DELTA_USD,
                stage_d_authorization=True,
                review_authorization=False,
            )
        )
    hours_after = ledger.state.cumulative_accelerator_hours
    rental_after = ledger.state.cumulative_rental_usd
    if abs(hours_after - hours_before) > 1e-12:
        raise InvalidConfigError("F08 accounting must not change accelerator-active hours")
    expected = rental_before + (0.0 if already else F08_REVIEW_DELTA_USD)
    if abs(rental_after - expected) > 1e-9:
        raise InvalidConfigError(f"cumulative_rental_usd {rental_after} != expected {expected}")
    if abs(rental_after - F08_REVIEW_CUMULATIVE_USD) > 1e-9 and not already:
        raise InvalidConfigError(
            f"cumulative_rental_usd {rental_after} != {F08_REVIEW_CUMULATIVE_USD}"
        )
    payload = ledger.as_dict()
    if payload["stage_d_authorized"] is not True:
        raise InvalidConfigError("Stage D authorization did not persist")
    return {
        "already_applied": already,
        "cumulative_rental_usd_before": rental_before,
        "cumulative_rental_usd_after": rental_after,
        "cumulative_accelerator_hours": hours_after,
        "stage_d_authorized": payload["stage_d_authorized"],
        "review_authorized": payload["review_authorized"],
        "stage_d_ceiling_usd": payload["stage_d_ceiling_usd"],
        "remaining_stage_d_usd": payload["remaining_stage_d_usd"],
        "remaining_to_hard_stop_usd": payload["remaining_to_hard_stop_usd"],
        "hard_stop_usd": HARD_STOP_USD,
        "provider": quote.name,
        "gpu_name": quote.gpu_name,
        "quoted_usd_per_hour": quote.quoted_usd_per_hour,
        "reconciliation_delta_usd": F08_REVIEW_DELTA_USD,
    }


def _assert_inherited_policies() -> None:
    from pom_resa_full.f06_correction import fallback_config_path

    digest = sha256_file(fallback_config_path())
    if digest != F06_FALLBACK_HANDOFF_SHA256:
        raise InvalidConfigError(f"f06_fallback_handoff.yaml mutated: {digest}")
    f07 = json.loads((artifacts_dir() / "F07" / "summary.json").read_text(encoding="utf-8"))
    if f07.get("learned_earned") is not False:
        raise InvalidConfigError("F08 must not inherit earned F07 admission/retention")
    if f07.get("selected_policy") != "recency":
        raise InvalidConfigError("F08 must inherit selected_policy=recency")
    if f07.get("r_earned") is not False:
        raise InvalidConfigError("F08 must not inherit earned F06 R")


def _build_f_chassis(cfg: PhaseFConfig) -> IntegratedChassis:
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(cfg.chassis, decoder=decoder, f_operator=cfg.f_operator)
    if not isinstance(chassis.fast_plastic, MoNeDeltaFastPlastic):
        raise InvalidConfigError("F08 requires MoNeDeltaFastPlastic")
    fallback = repo_root() / cfg.f06_fallback_checkpoint
    if not fallback.is_dir():
        fallback = fallback_checkpoint_dir()
    r_weights = fallback / "static_modules" / "r_stateless.safetensors"
    if r_weights.is_file():
        raise InvalidConfigError("F08 must not load unearned R weights")
    return chassis


def _build_e_chassis(cfg: PhaseFConfig) -> IntegratedChassis:
    phase_c = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    decoder = build_decoder(phase_c.chassis.backbone)
    chassis = build_chassis(
        phase_c.chassis,
        decoder=decoder,
        writer_spec=phase_c.writer,
        consolidator_spec=phase_c.consolidator,
    )
    ckpt = repo_root() / cfg.f04_checkpoint
    if not ckpt.is_dir():
        ckpt = f04_checkpoint_dir()
    from safetensors.torch import load_file

    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("E-only comparison requires IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("E-only comparison requires LearnedBoundaryConsolidator")
    chassis.router.load_state_dict(load_file(str(ckpt / "static_modules" / ROUTER_WEIGHTS_NAME)))
    chassis.consolidator.load_state_dict(
        load_file(str(ckpt / "static_modules" / CPSI_WEIGHTS_NAME))
    )
    chassis.freeze_router()
    chassis.freeze_cpsi()
    return chassis


def _probe_answer(chassis: IntegratedChassis, cue: torch.Tensor, answer: int) -> bool:
    logits = chassis.probe(cue.to(device=chassis.decoder.device))
    pred = int(logits[0, -1].argmax().item())
    return pred == answer


def _eval_oneshot_f(
    chassis: IntegratedChassis, episodes: list[FastOneshotEpisode]
) -> dict[str, Any]:
    hits = 0
    n = 0
    read_s = 0.0
    update_s = 0.0
    for ep in episodes:
        chassis.reset_fast_plastic()
        for event in ep.bindings:
            cue = cue_ids(event).to(device=chassis.decoder.device)
            t0 = time.perf_counter()
            chassis.write_fast_binding(cue, event.answer_token)
            update_s += time.perf_counter() - t0
        for event in ep.bindings:
            cue = cue_ids(event).to(device=chassis.decoder.device)
            t0 = time.perf_counter()
            ok = _probe_answer(chassis, cue, event.answer_token)
            read_s += time.perf_counter() - t0
            hits += int(ok)
            n += 1
    return {
        "accuracy": hits / n if n else 0.0,
        "n": n,
        "read_latency_s": read_s / n if n else 0.0,
        "update_latency_s": update_s / max(1, n),
    }


def _eval_oneshot_e(
    chassis: IntegratedChassis, episodes: list[FastOneshotEpisode]
) -> dict[str, Any]:
    hits = 0
    n = 0
    read_s = 0.0
    update_s = 0.0
    for ep in episodes:
        chassis.reset_episodic()
        for event in ep.bindings:
            cue = cue_ids(event).to(device=chassis.decoder.device)
            t0 = time.perf_counter()
            chassis.write_binding(cue, event.answer_token)
            update_s += time.perf_counter() - t0
        for event in ep.bindings:
            cue = cue_ids(event).to(device=chassis.decoder.device)
            t0 = time.perf_counter()
            ok = _probe_answer(chassis, cue, event.answer_token)
            read_s += time.perf_counter() - t0
            hits += int(ok)
            n += 1
    return {
        "accuracy": hits / n if n else 0.0,
        "n": n,
        "read_latency_s": read_s / n if n else 0.0,
        "update_latency_s": update_s / max(1, n),
    }


def _eval_oneshot_null_f(
    chassis: IntegratedChassis, episodes: list[FastOneshotEpisode]
) -> dict[str, Any]:
    hits = 0
    n = 0
    chassis.reset_fast_plastic()
    for ep in episodes:
        for event in ep.bindings:
            cue = cue_ids(event).to(device=chassis.decoder.device)
            hits += int(_probe_answer(chassis, cue, event.answer_token))
            n += 1
    return {"accuracy": hits / n if n else 0.0, "n": n}


def _stream_value(chassis: IntegratedChassis, token: int) -> torch.Tensor:
    return encode_value(chassis.decoder, token, value_scale=chassis.f_operator.value_scale).to(
        device=chassis.decoder.device
    )


def _eval_diffuse_f(
    chassis: IntegratedChassis, episodes: list[FastDiffuseEpisode]
) -> dict[str, Any]:
    hits = 0
    n = 0
    for ep in episodes:
        chassis.reset_fast_plastic()
        for tok in ep.tokens:
            ids = torch.tensor([[tok]], dtype=torch.long, device=chassis.decoder.device)
            chassis.observe_fast(ids, value=_stream_value(chassis, tok))
        for tok in ep.probes:
            cue = torch.tensor([[tok]], dtype=torch.long, device=chassis.decoder.device)
            hits += int(_probe_answer(chassis, cue, tok))
            n += 1
    return {"accuracy": hits / n if n else 0.0, "n": n}


def _eval_diffuse_e(
    chassis: IntegratedChassis, episodes: list[FastDiffuseEpisode]
) -> dict[str, Any]:
    hits = 0
    n = 0
    for ep in episodes:
        chassis.reset_episodic()
        for tok in ep.tokens:
            ids = torch.tensor([[tok]], dtype=torch.long, device=chassis.decoder.device)
            chassis.write_binding(ids, tok)
        for tok in ep.probes:
            cue = torch.tensor([[tok]], dtype=torch.long, device=chassis.decoder.device)
            hits += int(_probe_answer(chassis, cue, tok))
            n += 1
    return {"accuracy": hits / n if n else 0.0, "n": n}


def _eval_reuse_f(
    chassis: IntegratedChassis, episodes: list[FastOneshotEpisode], n_queries: int
) -> dict[str, Any]:
    hits = 0
    n = 0
    for ep in episodes:
        chassis.reset_fast_plastic()
        for event in ep.bindings:
            cue = cue_ids(event).to(device=chassis.decoder.device)
            chassis.write_fast_binding(cue, event.answer_token)
        for _ in range(n_queries):
            for event in ep.bindings:
                cue = cue_ids(event).to(device=chassis.decoder.device)
                hits += int(_probe_answer(chassis, cue, event.answer_token))
                n += 1
    return {"accuracy": hits / n if n else 0.0, "n": n}


def _eval_reuse_e(
    chassis: IntegratedChassis, episodes: list[FastOneshotEpisode], n_queries: int
) -> dict[str, Any]:
    hits = 0
    n = 0
    for ep in episodes:
        chassis.reset_episodic()
        for event in ep.bindings:
            cue = cue_ids(event).to(device=chassis.decoder.device)
            chassis.write_binding(cue, event.answer_token)
        for _ in range(n_queries):
            for event in ep.bindings:
                cue = cue_ids(event).to(device=chassis.decoder.device)
                hits += int(_probe_answer(chassis, cue, event.answer_token))
                n += 1
    return {"accuracy": hits / n if n else 0.0, "n": n}


def _run_census(chassis: IntegratedChassis, out: Path) -> dict[str, Any]:
    assert isinstance(chassis.fast_plastic, MoNeDeltaFastPlastic)
    chassis.reset_fast_plastic()
    hidden = torch.randn(1, 2, chassis.decoder.hidden_dim(), device=chassis.decoder.device)
    value = torch.randn(chassis.decoder.hidden_dim(), device=chassis.decoder.device)
    formed = chassis.fast_plastic.update(hidden, chassis.state.F, value=value)
    assert formed is not None
    chassis.state.F = formed
    snap = out / "census_snapshot"
    save_state(chassis.state, snap)
    census = census_state(
        chassis.state, snapshot_dir=snap, undeclared=chassis.hidden_carrier_scan()
    )
    omit_rows: list[dict[str, Any]] = []
    for field in CENSUS_FIELDS:
        omitted = omit_field(formed, field)
        row = continuation_diverges(chassis.fast_plastic, hidden, formed, omitted, value=value)
        row["field"] = field
        omit_rows.append(row)
    payload = {
        "schema_version": chassis.state.schema_version,
        "present": chassis.state.present(),
        "logical_bytes_by_class": census.logical_bytes_by_class,
        "serialized_bytes_by_class": census.serialized_bytes_by_class,
        "total_logical_bytes": census.total_logical_bytes,
        "total_serialized_bytes": census.total_serialized_bytes,
        "tensors": [t.__dict__ for t in census.tensors],
        "undeclared": census.undeclared,
        "hidden_carrier_scan": census.hidden_carrier_scan,
        "expected_f_logical_bytes": f_logical_bytes(
            n_layers=chassis.config.fast_plastic.n_layers,
            rank=chassis.config.fast_plastic.rank,
            hidden_dim=chassis.config.fast_plastic.hidden_dim,
        ),
        "omission_tests": omit_rows,
        "all_fields_required": all(bool(r["required"]) for r in omit_rows),
        "state_hash": census.state_hash,
    }
    write_json(out / "f_state_census.json", payload)
    return payload


def _write_restore_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# F08 fresh-process F restore",
        "",
        f"- Read max_abs: {payload['read_max_abs']}",
        f"- Read passed: {payload['read_ok']}",
        f"- Update hash match: {payload['update_hash_match']}",
        f"- Worker pid: {payload['worker_pid']}",
        f"- Parent pid: {payload['parent_pid']}",
        f"- F logical bytes: {payload['f_logical_bytes']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def restore_worker_main(snapshot: Path, out: Path, config_path: Path) -> dict[str, Any]:
    cfg = load_phase_f_config(config_path)
    state = load_state(snapshot)
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(cfg.chassis, decoder=decoder, state=state, f_operator=cfg.f_operator)
    cue = torch.load(
        snapshot / "input_ids.pt", map_location=chassis.decoder.device, weights_only=True
    )
    logits = chassis.probe(cue)
    after_read_hash = hash_state(chassis.state)
    update_cue_path = snapshot / "update_cue.pt"
    after_update_hash = after_read_hash
    if update_cue_path.is_file():
        update_cue = torch.load(
            update_cue_path, map_location=chassis.decoder.device, weights_only=True
        )
        answer_raw = json.loads((snapshot / "update_answer.json").read_text(encoding="utf-8"))
        answer = int(answer_raw["answer"])
        chassis.write_fast_binding(update_cue, answer)
        after_update_hash = hash_state(chassis.state)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(logits.detach().cpu(), out / "logits.pt")
    result = {
        "after_read_hash": after_read_hash,
        "after_update_hash": after_update_hash,
        "pid": os.getpid(),
        "hidden_carriers": chassis.hidden_carrier_scan(),
    }
    write_json(out / "worker_result.json", result)
    return result


def _run_restore(chassis: IntegratedChassis, cfg: PhaseFConfig, out: Path) -> dict[str, Any]:
    chassis.reset_fast_plastic()
    event_a = iter_f_oneshot_episodes(
        cfg.f_curriculum,
        vocab_size=cfg.chassis.backbone.vocab_size,
        partition="engineering_holdout",
    )[0].bindings[0]
    cue = cue_ids(event_a).to(device=chassis.decoder.device)
    chassis.write_fast_binding(cue, event_a.answer_token)
    parent_logits = chassis.probe(cue)
    snap = out / "restore_snapshot"
    write_restore_snapshot(snap, state=chassis.state, input_ids=cue, logits=parent_logits)
    update_event = iter_f_oneshot_episodes(
        cfg.f_curriculum,
        vocab_size=cfg.chassis.backbone.vocab_size,
        partition="engineering_holdout",
    )[1].bindings[0]
    update_cue = cue_ids(update_event).to(device=chassis.decoder.device)
    torch.save(update_cue.detach().cpu(), snap / "update_cue.pt")
    (snap / "update_answer.json").write_text(
        json.dumps({"answer": update_event.answer_token}), encoding="utf-8"
    )
    parent_after = chassis.state.clone()
    chassis.write_fast_binding(update_cue, update_event.answer_token)
    parent_update_hash = hash_state(chassis.state)
    worker_out = out / "restore_worker"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "f08-restore-worker",
            "--snapshot",
            str(snap),
            "--out",
            str(worker_out),
            "--config",
            str(repo_root() / "configs" / "resa_full" / "phase_f.yaml"),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root()),
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"f08-restore-worker failed: {proc.stderr}\n{proc.stdout}")
    worker = json.loads((worker_out / "worker_result.json").read_text(encoding="utf-8"))
    child_logits = torch.load(worker_out / "logits.pt", map_location="cpu", weights_only=True)
    diff = (parent_logits.float().cpu() - child_logits.float().cpu()).abs()
    max_abs = float(diff.max().item())
    read_ok = max_abs <= cfg.thresholds.f_restore_max_abs
    try:
        compare_logits(
            parent_logits.cpu(),
            child_logits,
            atol=cfg.thresholds.f_restore_max_abs,
            rtol=cfg.chassis.restore_tolerance.logits_rtol,
        )
    except RestoreMismatchError:
        pass
    payload = {
        "read_max_abs": max_abs,
        "read_ok": read_ok,
        "update_hash_match": worker["after_update_hash"] == parent_update_hash,
        "parent_update_hash": parent_update_hash,
        "worker_update_hash": worker["after_update_hash"],
        "worker_pid": worker["pid"],
        "parent_pid": os.getpid(),
        "f_logical_bytes": f_logical_bytes(
            n_layers=cfg.chassis.fast_plastic.n_layers,
            rank=cfg.chassis.fast_plastic.rank,
            hidden_dim=cfg.chassis.fast_plastic.hidden_dim,
        ),
        "pre_update_state_present": parent_after.present(),
        "worker_hidden_carriers": worker["hidden_carriers"],
    }
    _write_restore_report(out / "f_restore_report.md", payload)
    write_json(out / "f_restore.json", payload)
    return payload


def _donor_rows(
    chassis: IntegratedChassis,
    cfg: PhaseFConfig,
    pairs: list[tuple[FastOneshotEpisode, FastOneshotEpisode]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    assert chassis.state.F is not None
    for left, right in pairs:
        chassis.reset_fast_plastic()
        cue_a = cue_ids(left.bindings[0]).to(device=chassis.decoder.device)
        chassis.write_fast_binding(cue_a, left.bindings[0].answer_token)
        f_a = chassis.state.F.clone()
        chassis.reset_fast_plastic()
        cue_b = cue_ids(right.bindings[0]).to(device=chassis.decoder.device)
        chassis.write_fast_binding(cue_b, right.bindings[0].answer_token)
        f_b = chassis.state.F.clone()

        def _pred(state_f: FastPlasticState, cue: torch.Tensor) -> int:
            chassis.state.F = state_f.clone()
            logits = chassis.probe(cue)
            return int(logits[0, -1].argmax().item())

        pred_aa = _pred(f_a, cue_a)
        pred_ab = _pred(f_b, cue_a)
        pred_ba = _pred(f_a, cue_b)
        pred_bb = _pred(f_b, cue_b)
        pred_null = _pred(empty_same_shape(f_a), cue_a)
        pred_rand = _pred(random_same_shape(f_a, seed=left.seed + 17), cue_a)
        chassis.state.F = f_a.clone()
        sham_logits = chassis.probe(cue_a)
        chassis.state.F = f_a.clone()
        sham2 = chassis.probe(cue_a)
        sham_same = int(sham_logits[0, -1].argmax().item()) == int(sham2[0, -1].argmax().item())
        rows.append(
            {
                "seed": left.seed,
                "answer_a": left.bindings[0].answer_token,
                "answer_b": right.bindings[0].answer_token,
                "pred_A_on_cueA": pred_aa,
                "pred_B_on_cueA": pred_ab,
                "pred_A_on_cueB": pred_ba,
                "pred_B_on_cueB": pred_bb,
                "intact_a": int(pred_aa == left.bindings[0].answer_token),
                "intact_b": int(pred_bb == right.bindings[0].answer_token),
                "swap_a_follows_donor": int(pred_ab == right.bindings[0].answer_token),
                "swap_b_follows_donor": int(pred_ba == left.bindings[0].answer_token),
                "null_correct_a": int(pred_null == left.bindings[0].answer_token),
                "random_correct_a": int(pred_rand == left.bindings[0].answer_token),
                "sham_same": int(sham_same),
            }
        )
    return rows


def run_f08(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_f.yaml"
    cfg = load_phase_f_config(config_path or default)
    _assert_inherited_policies()
    out = out_dir or (artifacts_dir() / "F08")
    out.mkdir(parents=True, exist_ok=True)
    billing = apply_f08_billing_and_stage_d(ResourceLedger())
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)
        torch.cuda.reset_peak_memory_stats()
    vocab = cfg.chassis.backbone.vocab_size
    assert_f_dev_holdout_disjoint(cfg.f_curriculum, vocab_size=vocab)
    hold_oneshot = iter_f_oneshot_episodes(
        cfg.f_curriculum, vocab_size=vocab, partition="engineering_holdout"
    )
    hold_diffuse = iter_f_diffuse_episodes(
        cfg.f_curriculum, vocab_size=vocab, partition="engineering_holdout"
    )
    reuse_eps = [ep for ep in hold_oneshot if ep.load == cfg.f_curriculum.n_reuse_bindings][
        : cfg.f_curriculum.n_oneshot
    ]
    if not reuse_eps:
        reuse_eps = iter_f_oneshot_episodes(
            cfg.f_curriculum,
            vocab_size=vocab,
            partition="engineering_holdout",
            loads=(cfg.f_curriculum.n_reuse_bindings,),
        )
    donor_pairs = iter_f_donor_pairs(
        cfg.f_curriculum, vocab_size=vocab, partition="engineering_holdout"
    )

    f_chassis = _build_f_chassis(cfg)
    census = _run_census(f_chassis, out)
    restore = _run_restore(f_chassis, cfg, out)

    f_oneshot = _eval_oneshot_f(f_chassis, hold_oneshot)
    f_null = _eval_oneshot_null_f(f_chassis, hold_oneshot)
    f_diffuse = _eval_diffuse_f(f_chassis, hold_diffuse)
    f_reuse = _eval_reuse_f(f_chassis, reuse_eps, cfg.f_curriculum.n_reuse_queries)

    e_chassis = _build_e_chassis(cfg)
    e_oneshot = _eval_oneshot_e(e_chassis, hold_oneshot)
    e_diffuse = _eval_diffuse_e(e_chassis, hold_diffuse)
    e_reuse = _eval_reuse_e(e_chassis, reuse_eps, cfg.f_curriculum.n_reuse_queries)

    e_bytes = 32 * 1024 * 2 * 4 + 32 * 4 * 2
    f_bytes = int(census["expected_f_logical_bytes"])
    e_vs_f = [
        {
            "task": "oneshot",
            "lane": "E",
            "accuracy": e_oneshot["accuracy"],
            "n": e_oneshot["n"],
            "state_bytes": e_bytes,
            "read_latency_s": e_oneshot["read_latency_s"],
            "update_latency_s": e_oneshot["update_latency_s"],
        },
        {
            "task": "oneshot",
            "lane": "F",
            "accuracy": f_oneshot["accuracy"],
            "n": f_oneshot["n"],
            "state_bytes": f_bytes,
            "read_latency_s": f_oneshot["read_latency_s"],
            "update_latency_s": f_oneshot["update_latency_s"],
        },
        {
            "task": "oneshot",
            "lane": "F_null",
            "accuracy": f_null["accuracy"],
            "n": f_null["n"],
            "state_bytes": 0,
            "read_latency_s": 0.0,
            "update_latency_s": 0.0,
        },
        {
            "task": "diffuse",
            "lane": "E",
            "accuracy": e_diffuse["accuracy"],
            "n": e_diffuse["n"],
            "state_bytes": e_bytes,
            "read_latency_s": 0.0,
            "update_latency_s": 0.0,
        },
        {
            "task": "diffuse",
            "lane": "F",
            "accuracy": f_diffuse["accuracy"],
            "n": f_diffuse["n"],
            "state_bytes": f_bytes,
            "read_latency_s": 0.0,
            "update_latency_s": 0.0,
        },
        {
            "task": "reuse",
            "lane": "E",
            "accuracy": e_reuse["accuracy"],
            "n": e_reuse["n"],
            "state_bytes": e_bytes,
            "read_latency_s": 0.0,
            "update_latency_s": 0.0,
        },
        {
            "task": "reuse",
            "lane": "F",
            "accuracy": f_reuse["accuracy"],
            "n": f_reuse["n"],
            "state_bytes": f_bytes,
            "read_latency_s": 0.0,
            "update_latency_s": 0.0,
        },
    ]
    _write_csv(out / "e_vs_f.csv", e_vs_f)
    donor = _donor_rows(f_chassis, cfg, donor_pairs)
    _write_csv(out / "f_donor_swap.csv", donor)
    donor_acc = (
        sum(r["swap_a_follows_donor"] + r["swap_b_follows_donor"] for r in donor) / (2 * len(donor))
        if donor
        else 0.0
    )
    intact_acc = (
        sum(r["intact_a"] + r["intact_b"] for r in donor) / (2 * len(donor)) if donor else 0.0
    )
    null_acc = sum(r["null_correct_a"] for r in donor) / len(donor) if donor else 0.0
    sham_acc = sum(r["sham_same"] for r in donor) / len(donor) if donor else 0.0

    f_state_only_lift = f_oneshot["accuracy"] - f_null["accuracy"]
    f_diffuse_lift_vs_e = f_diffuse["accuracy"] - e_diffuse["accuracy"]
    f_reuse_lift_vs_e = f_reuse["accuracy"] - e_reuse["accuracy"]
    complementary = max(f_diffuse_lift_vs_e, f_reuse_lift_vs_e)
    carrier_ok = (
        bool(census["all_fields_required"])
        and census["undeclared"] == []
        and bool(restore["read_ok"])
        and bool(restore["update_hash_match"])
        and f_state_only_lift >= cfg.thresholds.f_min_state_only_lift
    )
    f_earned = carrier_ok and complementary >= cfg.thresholds.f_complementary_min_lift_vs_e
    donor_ok = (
        donor_acc >= cfg.thresholds.f_donor_min_accuracy
        and null_acc <= cfg.thresholds.f_null_max_accuracy
        and sham_acc >= 1.0 - 1e-12
    )
    status = "PASS"
    if not census["all_fields_required"] or census["undeclared"]:
        status = "FAIL"
    elif not restore["read_ok"] or not restore["update_hash_match"]:
        status = "FAIL"
    # Valid carrier without complementary utility still PASSes with F disabled.
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    summary = {
        "status": status,
        "work_package": "F08",
        "f_earned": f_earned,
        "f_active": f_earned,
        "carrier_ok": carrier_ok,
        "complementary_lift": complementary,
        "f_state_only_lift": f_state_only_lift,
        "donor_swap_accuracy": donor_acc,
        "donor_ok": donor_ok,
        "intact_accuracy": intact_acc,
        "null_accuracy": null_acc,
        "sham_accuracy": sham_acc,
        "census": census,
        "restore": restore,
        "e_vs_f": e_vs_f,
        "selected_capacity_policy": "recency",
        "selected_reader_policy": "always_use_e",
        "enable_trust_gate": False,
        "r_earned": False,
        "learned_admission_earned": False,
        "billing": billing,
        "device": cfg.chassis.backbone.device,
        "dtype": cfg.chassis.backbone.dtype,
        "model_id": cfg.chassis.backbone.model_id,
        "revision": cfg.chassis.backbone.revision,
        "wall_time_s": wall,
        "peak_alloc_bytes": peak,
        "p_sep_enabled": False,
        "episode_addressability_claimed": False,
    }
    write_json(out / "summary.json", summary)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F08",
                description=(
                    "MoNe-like F census/restore/E-vs-F/donor "
                    f"(status={status}; f_earned={f_earned})"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
                failed_run=status != "PASS",
            )
        )
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "f_state_census.json",
            "f_restore_report.md",
            "f_restore.json",
            "e_vs_f.csv",
            "f_donor_swap.csv",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(
        out / "manifest.json", records, work_package="F08", status=status, f_earned=f_earned
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full qualify-f")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_f.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F08"))
    args = parser.parse_args(argv or [])
    summary = run_f08(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] == "PASS",
                "status": summary["status"],
                "f_earned": summary["f_earned"],
            }
        )
    )
    return 0 if summary["status"] == "PASS" else 1
