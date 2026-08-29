"""F04 evidence runner: train Cpsi, revision eval, lesion, raw-commit baseline."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import PhaseCConfig, load_phase_c_config, load_phase_e_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME, checkpoint_dir
from pom_resa_full.f03_runner import (
    _oracle_canary,
    _peak_alloc_bytes,
    _probe_episode,
    _run_episode_writes,
)
from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.memory.consolidator import (
    FixedRawCommit,
    LearnedBoundaryConsolidator,
    occupied_key_cosines,
)
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import (
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    PersistenceEpisode,
    assert_dev_holdout_disjoint,
    cue_ids,
    iter_holdout_episodes,
    iter_revision_dev_episodes,
    iter_revision_holdout_episodes,
)
from pom_resa_full.training.tbptt import build_tbptt


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _filter_metric_rows(
    rows: list[dict[str, Any]], variants: tuple[str, ...]
) -> list[dict[str, Any]]:
    allowed = set(variants)
    return [r for r in rows if str(r["variant"]) in allowed]


def _weighted_mean(rows: list[dict[str, Any]], key: str, *, n_key: str = "n") -> float:
    total_n = sum(int(r[n_key]) for r in rows)
    if total_n <= 0:
        return 0.0
    return sum(float(r[key]) * int(r[n_key]) for r in rows) / float(total_n)


def _load_f03_router(chassis: IntegratedChassis, ckpt: Path) -> str:
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F04 requires IndependentScoreTopKRouter")
    path = ckpt / "static_modules" / ROUTER_WEIGHTS_NAME
    if not path.is_file():
        raise InvalidConfigError(f"missing F03 router checkpoint {path}")
    payload = load_file(str(path), device="cpu")
    chassis.router.load_state_dict(payload)
    return str(path)


def _build_f04_chassis(cfg: PhaseCConfig, *, enable_cpsi: bool) -> IntegratedChassis:
    decoder = build_decoder(cfg.chassis.backbone)
    flags = cfg.chassis.flags
    if not enable_cpsi:
        from dataclasses import replace

        flags = replace(flags, enable_Cpsi=False)
        chassis_cfg = replace(cfg.chassis, flags=flags, work_package="F04")
    else:
        chassis_cfg = cfg.chassis
    chassis = build_chassis(
        chassis_cfg,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
    )
    ckpt = repo_root() / cfg.f03_checkpoint
    if not ckpt.is_dir():
        ckpt = checkpoint_dir()
    _load_f03_router(chassis, ckpt)
    if cfg.training.freeze_router:
        chassis.freeze_router()
    return chassis


def _gate_step(
    chassis: IntegratedChassis,
    event_cue: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    gate_weight: float,
) -> float:
    if optimizer is None or not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        return 0.0
    if chassis.state.E is None or float(chassis.state.E.occupancy.sum().item()) <= 0.0:
        return 0.0
    key = chassis.writer.encode_key(chassis.decoder, event_cue)
    cosines = occupied_key_cosines(key, chassis.state.E)
    loss = gate_weight * chassis.consolidator.gate_loss(cosines.max())
    optimizer.zero_grad()
    loss.backward()  # type: ignore[no-untyped-call]
    optimizer.step()
    return float(loss.detach().item())


def _write_one(
    chassis: IntegratedChassis,
    event_cue: torch.Tensor,
    answer_token: int,
    *,
    optimizer: torch.optim.Optimizer | None,
    gate_weight: float,
) -> dict[str, Any]:
    assert chassis.state.E is not None
    before = chassis.state.E.clone()
    gate_loss_val = _gate_step(chassis, event_cue, optimizer, gate_weight)
    out = chassis.write_binding(event_cue, answer_token)
    assert chassis.state.E is not None
    touched = set(out.trace.write.selected_slots)
    assert_untouched_slots(before, chassis.state.E, touched=touched)
    chassis.hard_boundary()
    report = chassis.consolidator.last_report
    return {
        "touched": list(report.touched_slots),
        "revision": report.revision,
        "match_cosine": report.match_cosine,
        "gate": report.gate,
        "cpsi_delta": report.cpsi_delta,
        "provenance_appended": report.provenance_appended,
        "gate_loss": gate_loss_val,
        "sanitation": out.sanitation.ok,
    }


def run_revision_episode(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    gate_weight: float = 0.0,
) -> dict[str, Any]:
    chassis.reset_episodic()
    write_rows: list[dict[str, Any]] = []
    for event in episode.bindings:
        write_rows.append(
            _write_one(
                chassis,
                cue_ids(event),
                event.answer_token,
                optimizer=optimizer,
                gate_weight=gate_weight,
            )
        )
    for _ in range(episode.delay_steps):
        chassis.hard_boundary()
    for event in episode.updates:
        write_rows.append(
            _write_one(
                chassis,
                cue_ids(event),
                event.answer_token,
                optimizer=optimizer,
                gate_weight=gate_weight,
            )
        )
    for _ in range(episode.delay_after_update):
        chassis.hard_boundary()
    target = _probe_episode(chassis, episode)
    unrelated_n = len(episode.unrelated_probes)
    unrelated_acc = 1.0
    if unrelated_n:
        unrelated_ep = PersistenceEpisode(
            bindings=(),
            probes=episode.unrelated_probes,
            delay_steps=0,
            variant=episode.variant,
            n_bindings=episode.n_bindings,
            seed=episode.seed,
            partition=episode.partition,
        )
        unrelated_acc = float(_probe_episode(chassis, unrelated_ep)["accuracy"])
    nll_mean = sum(p["nll"] for p in target["probes"]) / float(target["n"]) if target["n"] else 0.0
    return {
        "accuracy": target["accuracy"],
        "n": target["n"],
        "unrelated_accuracy": unrelated_acc,
        "unrelated_n": unrelated_n,
        "nll": nll_mean,
        "writes": write_rows,
        "n_revisions": sum(1 for w in write_rows if w["revision"]),
    }


def _eval_revision_rows(
    chassis: IntegratedChassis, episodes: list[PersistenceEpisode]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        result = run_revision_episode(chassis, episode)
        rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "seed": episode.seed,
                "partition": episode.partition,
                "accuracy": result["accuracy"],
                "n": result["n"],
                "unrelated_accuracy": result["unrelated_accuracy"],
                "unrelated_n": result["unrelated_n"],
                "nll": result["nll"],
                "n_revisions": result["n_revisions"],
            }
        )
    return rows


def _f03_basic_binding_regression(chassis: IntegratedChassis, cfg: PhaseCConfig) -> dict[str, Any]:
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    hold = [
        ep
        for ep in iter_holdout_episodes(
            phase_e.curriculum, vocab_size=cfg.chassis.backbone.vocab_size, n_per_load=1
        )
        if ep.n_bindings in {1, 4, 8} and ep.variant == "plain"
    ]
    rows: list[dict[str, Any]] = []
    for episode in hold:
        _run_episode_writes(
            chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        probed = _probe_episode(chassis, episode)
        rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "accuracy": probed["accuracy"],
                "n": probed["n"],
            }
        )
    acc = _weighted_mean(rows, "accuracy") if rows else 0.0
    return {
        "rows": rows,
        "weighted_accuracy": acc,
        "passed": acc >= cfg.thresholds.f03_regression_min_accuracy,
        "min_accuracy": cfg.thresholds.f03_regression_min_accuracy,
    }


def run_f04(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_c.yaml"
    cfg = load_phase_c_config(config_path or default)
    out = out_dir or (artifacts_dir() / "F04")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)

    vocab = cfg.chassis.backbone.vocab_size
    dev_eps = iter_revision_dev_episodes(
        cfg.curriculum,
        vocab_size=vocab,
        seed=cfg.training.seed,
        episodes_per_load=cfg.training.episodes_per_load,
    )
    hold_eps = iter_revision_holdout_episodes(cfg.curriculum, vocab_size=vocab, n_per_variant=1)
    assert_dev_holdout_disjoint(dev_eps, hold_eps)
    tbptt = build_tbptt()

    chassis = _build_f04_chassis(cfg, enable_cpsi=True)
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F04 Cpsi path requires LearnedBoundaryConsolidator")
    params = [p for p in chassis.consolidator.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.training.cpsi_lr) if params else None
    curves: list[dict[str, Any]] = []
    for ep_i, episode in enumerate(dev_eps):
        result = run_revision_episode(
            chassis,
            episode,
            optimizer=optimizer,
            gate_weight=cfg.training.gate_aux_weight,
        )
        curves.append(
            {
                "episode": ep_i,
                "partition": "dev",
                "variant": episode.variant,
                "n_bindings": episode.n_bindings,
                "accuracy": result["accuracy"],
                "unrelated_accuracy": result["unrelated_accuracy"],
                "nll": result["nll"],
                "n_revisions": result["n_revisions"],
                "tbptt_horizon": tbptt.horizon,
            }
        )

    revision_rows = _eval_revision_rows(chassis, hold_eps)
    regression = _f03_basic_binding_regression(chassis, cfg)

    cpsi_weights = {
        name: float(tensor.detach().cpu().item())
        for name, tensor in chassis.consolidator.state_dict().items()
    }
    write_json(out / "cpsi_weights.json", cpsi_weights)
    provenance: list[dict[str, Any]] = []
    if chassis.consolidator.provenance is not None:
        provenance = chassis.consolidator.provenance.as_list()
    write_json(out / "provenance.json", {"records": provenance, "n": len(provenance)})

    saved_cpsi = chassis.consolidator.state_dict()
    chassis.lesion_cpsi_to_raw_commit()
    lesion_rows = _eval_revision_rows(chassis, hold_eps)
    restored = LearnedBoundaryConsolidator(
        match_scale=cfg.consolidator.match_scale,
        match_bias=cfg.consolidator.match_bias,
        residual_scale=cfg.consolidator.residual_scale,
        gate_threshold=cfg.consolidator.gate_threshold,
        match_min_cosine=cfg.consolidator.match_min_cosine,
        allow_global_rewrite=cfg.consolidator.allow_global_rewrite,
        research_provenance=cfg.consolidator.research_provenance,
        max_touched=cfg.consolidator.max_touched,
    )
    restored.load_state_dict(saved_cpsi)
    chassis.consolidator = restored

    raw_chassis = _build_f04_chassis(cfg, enable_cpsi=False)
    if not isinstance(raw_chassis.consolidator, FixedRawCommit):
        raise InvalidConfigError("raw-commit baseline must use FixedRawCommit")
    raw_rows = _eval_revision_rows(raw_chassis, hold_eps)

    metric_variants = cfg.thresholds.revision_metric_variants
    metric_cpsi = _filter_metric_rows(revision_rows, metric_variants)
    metric_lesion = _filter_metric_rows(lesion_rows, metric_variants)
    metric_raw = _filter_metric_rows(raw_rows, metric_variants)
    cpsi_acc = _weighted_mean(metric_cpsi, "accuracy")
    lesion_acc = _weighted_mean(metric_lesion, "accuracy")
    raw_acc = _weighted_mean(metric_raw, "accuracy")
    composite_cpsi = _weighted_mean(revision_rows, "accuracy")
    composite_raw = _weighted_mean(raw_rows, "accuracy")
    unrelated_acc = _weighted_mean(revision_rows, "unrelated_accuracy", n_key="unrelated_n")
    raw_unrelated = _weighted_mean(raw_rows, "unrelated_accuracy", n_key="unrelated_n")
    exception_cpsi = _weighted_mean(_filter_metric_rows(revision_rows, ("exception",)), "accuracy")
    exception_raw = _weighted_mean(_filter_metric_rows(raw_rows, ("exception",)), "accuracy")
    lift = cpsi_acc - raw_acc
    lesion_drop = cpsi_acc - lesion_acc
    exception_ok = exception_cpsi >= exception_raw - cfg.thresholds.unrelated_max_drop
    unrelated_ok = unrelated_acc >= raw_unrelated - cfg.thresholds.unrelated_max_drop
    cpsi_earns = (
        cpsi_acc >= cfg.thresholds.revision_min_accuracy
        and lift >= cfg.thresholds.revision_min_lift_vs_raw
        and lesion_drop >= cfg.thresholds.lesion_min_drop
        and unrelated_ok
        and exception_ok
        and bool(regression["passed"])
    )
    canary = _oracle_canary(chassis, cfg)  # type: ignore[arg-type]
    undeclared = chassis.hidden_carrier_scan()
    census = census_state(
        chassis.state,
        snapshot_dir=out / "snapshot",
        undeclared=undeclared,
        hidden_carrier_scan="PASS" if not undeclared else "FAIL",
    )
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    hidden_ok = not undeclared
    if cpsi_earns and canary["passed"] and hidden_ok:
        status = "PASS"
        cpsi_active = True
    elif bool(regression["passed"]) and canary["passed"] and hidden_ok:
        status = "PASS"
        cpsi_active = False
    else:
        status = "FAIL"
        cpsi_active = False

    summary = {
        "status": status,
        "work_package": "F04",
        "cpsi_active": cpsi_active,
        "cpsi_earned": cpsi_earns,
        "revision_accuracy": cpsi_acc,
        "raw_commit_accuracy": raw_acc,
        "lesion_accuracy": lesion_acc,
        "revision_lift_vs_raw": lift,
        "lesion_drop": lesion_drop,
        "composite_accuracy": composite_cpsi,
        "composite_raw_accuracy": composite_raw,
        "exception_accuracy": exception_cpsi,
        "exception_raw_accuracy": exception_raw,
        "unrelated_accuracy": unrelated_acc,
        "raw_unrelated_accuracy": raw_unrelated,
        "f03_regression": regression,
        "oracle_canary": canary,
        "cpsi_weights": cpsi_weights,
        "provenance_records": len(provenance),
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
            "hidden_carrier_scan": census.hidden_carrier_scan,
        },
        "device": cfg.chassis.backbone.device,
        "dtype": cfg.chassis.backbone.dtype,
        "model_id": cfg.chassis.backbone.model_id,
        "revision": cfg.chassis.backbone.revision,
        "wall_time_s": wall,
        "peak_alloc_bytes": peak,
        "trainable_cpsi_parameters": sum(p.numel() for p in params),
        "frozen_backbone_parameters": chassis.decoder.parameter_counts()["frozen"],
        "frozen_router": cfg.training.freeze_router,
        "tbptt_horizon": tbptt.horizon,
        "p_sep_enabled": False,
    }
    write_json(out / "training_curves.json", {"episodes": curves})
    _write_csv(out / "revision_results.csv", revision_rows)
    _write_csv(out / "cpsi_lesion.csv", lesion_rows)
    _write_csv(out / "raw_commit_baseline.csv", raw_rows)
    write_json(out / "summary.json", summary)

    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F04",
                description="Cpsi boundary consolidation train + lesion + raw-commit baseline",
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                throughput_tokens_per_s=0.0,
            )
        )
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "revision_results.csv",
            "cpsi_lesion.csv",
            "raw_commit_baseline.csv",
            "training_curves.json",
            "cpsi_weights.json",
            "provenance.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package="F04", status=status)
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full train-cpsi")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_c.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F04"))
    args = parser.parse_args(argv or [])
    summary = run_f04(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] == "PASS",
                "status": summary["status"],
                "cpsi_active": summary["cpsi_active"],
            }
        )
    )
    return 0 if summary["status"] == "PASS" else 1
