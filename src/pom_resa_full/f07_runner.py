"""F07 evidence runner: admission/retention under capacity pressure."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import (
    PhaseRetentionConfig,
    load_f06_fallback_config,
    load_phase_c_config,
    load_phase_e_config,
    load_phase_retention_config,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.retention import (
    ALL_POLICIES,
    best_simple_policy,
    identity_correlations,
    learned_beats_simple,
    summarize_policy_rows,
)
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _oracle_canary, _peak_alloc_bytes
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME, f04_checkpoint_dir
from pom_resa_full.f04_runner import _f03_basic_binding_regression, _write_csv
from pom_resa_full.f05_correction import load_split_s_modules
from pom_resa_full.f05_runner import _load_f04_static
from pom_resa_full.f06_correction import fallback_checkpoint_dir, fallback_config_path
from pom_resa_full.memory.admission import (
    ADMISSION_FEATURE_NAMES,
    AlwaysWriteAdmission,
    LearnedAdmission,
    RandomAdmission,
    WriteIntent,
    admission_features,
    assert_admission_features_nonleaking,
)
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.governance import AlwaysUseEGovernance
from pom_resa_full.memory.retention import (
    FIFORetention,
    LearnedRetention,
    NoOpRetention,
    RandomRetention,
    RecencyRetention,
    WeakestRetention,
    n_occupied,
    occupancy_bytes,
)
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    RetentionEpisode,
    assert_retention_dev_holdout_disjoint,
    cue_ids,
    iter_retention_dev_episodes,
    iter_retention_holdout_episodes,
)
from pom_resa_full.training.tbptt import build_tbptt

ADMISSION_WEIGHTS_NAME = "admission_learned.safetensors"
RETENTION_WEIGHTS_NAME = "retention_learned.safetensors"
F07_CHECKPOINT = "F07_admission_retention_v1"
F06_FALLBACK_HANDOFF_SHA256 = "7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f"


def _load_f06_fallback_static(chassis: IntegratedChassis, ckpt: Path) -> None:
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F07 requires IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F07 requires LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F07 requires GDN2ContextState")
    router_path = ckpt / "static_modules" / ROUTER_WEIGHTS_NAME
    cpsi_path = ckpt / "static_modules" / CPSI_WEIGHTS_NAME
    if not router_path.is_file():
        raise InvalidConfigError(f"missing F06 fallback router {router_path}")
    if not cpsi_path.is_file():
        raise InvalidConfigError(f"missing F06 fallback Cpsi {cpsi_path}")
    chassis.router.load_state_dict(load_file(str(router_path), device="cpu"))
    chassis.consolidator.load_state_dict(load_file(str(cpsi_path), device="cpu"))
    load_split_s_modules(chassis.context, ckpt / "static_modules")
    chassis.freeze_router()
    chassis.freeze_cpsi()
    chassis.context.freeze_query_bias()
    for param in chassis.context.parameters():
        param.requires_grad_(False)
    r_weights = ckpt / "static_modules" / "r_stateless.safetensors"
    if r_weights.is_file():
        raise InvalidConfigError("F06 fallback must not ship unearned R weights as active modules")


def _assert_f06_inheritance(cfg: PhaseRetentionConfig) -> None:
    handoff_path = fallback_config_path()
    digest = sha256_file(handoff_path)
    if digest != F06_FALLBACK_HANDOFF_SHA256:
        raise InvalidConfigError(f"f06_fallback_handoff.yaml mutated: {digest}")
    inherited = load_f06_fallback_config(handoff_path)
    if inherited.handoff.selected_policy != "always_use_e":
        raise InvalidConfigError("F07 must inherit always_use_e")
    if inherited.handoff.r_earned or inherited.handoff.r_active:
        raise InvalidConfigError("F07 must not inherit earned R")
    if cfg.handoff.selected_policy != "always_use_e":
        raise InvalidConfigError("phase_retention handoff must remain always_use_e")
    if cfg.chassis.flags.enable_trust_gate:
        raise InvalidConfigError("F07 must not enable the unearned trust gate")
    expected = "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1"
    if cfg.f06_fallback_checkpoint != expected:
        raise InvalidConfigError("F07 must start from F06_fallback_E_Cpsi_S_v1")


def _build_f07_chassis(cfg: PhaseRetentionConfig) -> IntegratedChassis:
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
    )
    if not isinstance(chassis.governance, AlwaysUseEGovernance):
        raise InvalidConfigError("F07 chassis must instantiate AlwaysUseEGovernance")
    chassis.capacity_slots = int(cfg.retention_operator.capacity_slots)
    ckpt = repo_root() / cfg.f06_fallback_checkpoint
    if not ckpt.is_dir():
        ckpt = fallback_checkpoint_dir()
    _load_f06_fallback_static(chassis, ckpt)
    return chassis


def install_policy(
    chassis: IntegratedChassis,
    name: str,
    cfg: PhaseRetentionConfig,
    *,
    learned_adm: LearnedAdmission | None = None,
    learned_ret: LearnedRetention | None = None,
) -> None:
    cap = int(cfg.retention_operator.capacity_slots)
    chassis.capacity_slots = cap
    seed = cfg.training.seed
    if name == "always_write":
        chassis.admission = AlwaysWriteAdmission()
        chassis.retention = NoOpRetention()
    elif name == "fifo":
        chassis.admission = AlwaysWriteAdmission()
        chassis.retention = FIFORetention(capacity_slots=cap)
    elif name == "recency":
        chassis.admission = AlwaysWriteAdmission()
        chassis.retention = RecencyRetention(capacity_slots=cap)
    elif name == "weakest":
        chassis.admission = AlwaysWriteAdmission()
        chassis.retention = WeakestRetention(capacity_slots=cap)
    elif name == "random":
        chassis.admission = RandomAdmission(p_admit=cfg.retention_operator.p_admit, seed=seed)
        chassis.retention = RandomRetention(capacity_slots=cap, seed=seed)
    elif name == "learned":
        if learned_adm is None or learned_ret is None:
            raise InvalidConfigError("learned policy requires trained modules")
        chassis.admission = learned_adm
        chassis.retention = learned_ret
        learned_ret.capacity_slots = cap
    else:
        raise InvalidConfigError(f"unknown retention policy {name!r}")


def _run_pressure_episode(
    chassis: IntegratedChassis,
    episode: RetentionEpisode,
    cfg: PhaseRetentionConfig,
) -> dict[str, Any]:
    chassis.reset_episodic()
    chassis.reset_context()
    n_events = len(episode.events)
    write_rows: list[dict[str, Any]] = []
    admitted_noise = 0
    n_noise = 0
    for index, event in enumerate(episode.events):
        if event.event_kind == "surprising_noise":
            n_noise += 1
        n_before = n_occupied(chassis.state.E) if chassis.state.E is not None else 0
        out = chassis.write_binding(
            cue_ids(event),
            event.answer_token,
            memory_class=event.memory_class,
            write_index=index,
            n_events=n_events,
        )
        admitted = bool(out.trace.write.selected_slots)
        if admitted and event.event_kind == "surprising_noise":
            admitted_noise += 1
        write_rows.append(
            {
                "partition": episode.partition,
                "template": episode.template,
                "seed": episode.seed,
                "write_index": index,
                "event_kind": event.event_kind,
                "memory_class": event.memory_class,
                "cue_token": event.cue_token,
                "answer_token": event.answer_token,
                "later_probe": int(event.later_probe),
                "admitted": int(admitted),
                "admission_score": out.trace.write.admission_score,
                "n_occupied_before": n_before,
                "selected_slot": out.trace.write.selected_slots[0]
                if out.trace.write.selected_slots
                else -1,
            }
        )
        chassis.hard_boundary()
    for _ in range(episode.delay_steps):
        chassis.hard_boundary()
    probe_rows: list[dict[str, Any]] = []
    correct = 0
    delayed_correct = 0
    delayed_n = 0
    typed_hit: dict[str, list[int]] = {"episodic": [], "schema": [], "provenance": [], "rule": []}
    for event in episode.probes:
        logits = chassis.probe(cue_ids(event))
        pred = int(logits[0, -1].argmax().item())
        ok = pred == event.answer_token
        correct += int(ok)
        if event.event_kind == "delayed_important":
            delayed_n += 1
            delayed_correct += int(ok)
        typed_hit.setdefault(event.memory_class, []).append(int(ok))
        probe_rows.append(
            {
                "event_kind": event.event_kind,
                "memory_class": event.memory_class,
                "cue_token": event.cue_token,
                "answer_token": event.answer_token,
                "predicted": pred,
                "correct": int(ok),
            }
        )
    n_probes = len(episode.probes)
    n_occ = n_occupied(chassis.state.E) if chassis.state.E is not None else 0
    occupied_b = occupancy_bytes(chassis.state.E) if chassis.state.E is not None else 0
    n_admitted = sum(int(r["admitted"]) for r in write_rows)
    useful_retained = correct
    false_eviction = 1.0 - (useful_retained / float(max(1, n_probes)))
    false_retention = admitted_noise / float(max(1, n_noise))
    typed = {
        name: (sum(vals) / float(len(vals)) if vals else 0.0) for name, vals in typed_hit.items()
    }
    return {
        "partition": episode.partition,
        "template": episode.template,
        "seed": episode.seed,
        "utility": correct / float(n_probes) if n_probes else 0.0,
        "n_probes": n_probes,
        "n_correct": correct,
        "write_rate": n_admitted / float(n_events) if n_events else 0.0,
        "n_admitted": n_admitted,
        "n_events": n_events,
        "noise_admission_rate": admitted_noise / float(max(1, n_noise)),
        "false_eviction": false_eviction,
        "false_retention": false_retention,
        "delayed_utility": delayed_correct / float(delayed_n) if delayed_n else 0.0,
        "useful_per_write": useful_retained / float(max(1, n_admitted)),
        "useful_per_occupied_byte": useful_retained / float(max(1, occupied_b)),
        "n_occupied_end": n_occ,
        "occupied_bytes": occupied_b,
        "capacity_slots": int(cfg.retention_operator.capacity_slots),
        "typed_episodic": typed.get("episodic", 0.0),
        "typed_schema": typed.get("schema", 0.0),
        "typed_provenance": typed.get("provenance", 0.0),
        "typed_rule": typed.get("rule", 0.0),
        "writes": write_rows,
        "probes": probe_rows,
    }


def _eval_policy(
    chassis: IntegratedChassis,
    episodes: list[RetentionEpisode],
    cfg: PhaseRetentionConfig,
    name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        result = _run_pressure_episode(chassis, episode, cfg)
        result["policy"] = name
        rows.append(result)
    return rows


def _train_learned(
    chassis: IntegratedChassis,
    episodes: list[RetentionEpisode],
    cfg: PhaseRetentionConfig,
    *,
    learned_adm: LearnedAdmission,
    learned_ret: LearnedRetention,
) -> list[dict[str, Any]]:
    assert_admission_features_nonleaking()
    params = [p for p in learned_adm.parameters() if p.requires_grad]
    params.extend(p for p in learned_ret.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(params, lr=cfg.training.admission_lr)
    curves: list[dict[str, Any]] = []
    cap = int(cfg.retention_operator.capacity_slots)
    learned_adm.train()
    learned_ret.train()
    install_policy(chassis, "learned", cfg, learned_adm=learned_adm, learned_ret=learned_ret)
    for epoch in range(cfg.training.n_epochs):
        losses: list[float] = []
        perm = torch.randperm(
            len(episodes), generator=torch.Generator().manual_seed(cfg.training.seed + epoch)
        )
        for idx in perm.tolist():
            episode = episodes[int(idx)]
            chassis.reset_episodic()
            chassis.reset_context()
            admit_logits: list[torch.Tensor] = []
            admit_labels: list[float] = []
            n_events = len(episode.events)
            for index, event in enumerate(episode.events):
                if chassis.state.E is None:
                    raise InvalidConfigError("learned train requires E")
                cue = cue_ids(event)
                key = chassis.writer.encode_key(chassis.decoder, cue)
                intent = WriteIntent(
                    write_index=index,
                    n_events=n_events,
                    memory_class=event.memory_class,
                    capacity_slots=cap,
                )
                feats = admission_features(key=key, state=chassis.state.E, intent=intent)
                logit = learned_adm.logit(feats)
                admit_logits.append(logit)
                admit_labels.append(1.0 if event.later_probe else 0.0)
                chassis.write_binding(
                    cue,
                    event.answer_token,
                    memory_class=event.memory_class,
                    write_index=index,
                    n_events=n_events,
                )
                chassis.hard_boundary()
            stacked = torch.stack(admit_logits)
            targets = torch.tensor(admit_labels, device=stacked.device, dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(stacked, targets)
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            losses.append(float(loss.detach().item()))
        curves.append(
            {
                "epoch": epoch,
                "loss": sum(losses) / float(len(losses)) if losses else 0.0,
                "n": len(losses),
            }
        )
    learned_adm.eval()
    learned_ret.eval()
    return curves


def run_f07(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_retention.yaml"
    cfg = load_phase_retention_config(config_path or default)
    _assert_f06_inheritance(cfg)
    out = out_dir or (artifacts_dir() / "F07")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)

    vocab = cfg.chassis.backbone.vocab_size
    assert_retention_dev_holdout_disjoint(cfg.retention_curriculum, vocab_size=vocab)
    dev = iter_retention_dev_episodes(
        cfg.retention_curriculum, vocab_size=vocab, seed=cfg.training.seed
    )
    hold = iter_retention_holdout_episodes(cfg.retention_curriculum, vocab_size=vocab)
    tbptt = build_tbptt()
    assert_admission_features_nonleaking()

    chassis = _build_f07_chassis(cfg)
    learned_adm = LearnedAdmission(
        hidden_dim=cfg.retention_operator.hidden_dim,
        l2_eps=cfg.retention_operator.l2_eps,
    )
    learned_ret = LearnedRetention(
        capacity_slots=cfg.retention_operator.capacity_slots,
        hidden_dim=max(8, cfg.retention_operator.hidden_dim // 2),
    )
    learned_adm.to(chassis.decoder.device)
    learned_ret.to(chassis.decoder.device)
    curves = _train_learned(chassis, dev, cfg, learned_adm=learned_adm, learned_ret=learned_ret)

    baseline_rows: list[dict[str, Any]] = []
    write_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for name in ALL_POLICIES:
        install_policy(chassis, name, cfg, learned_adm=learned_adm, learned_ret=learned_ret)
        rows = _eval_policy(chassis, hold, cfg, name)
        summary = summarize_policy_rows(name, rows)
        summaries.append(summary)
        for row in rows:
            baseline_rows.append(
                {
                    "policy": name,
                    "partition": row["partition"],
                    "template": row["template"],
                    "seed": row["seed"],
                    "utility": row["utility"],
                    "write_rate": row["write_rate"],
                    "noise_admission_rate": row["noise_admission_rate"],
                    "false_eviction": row["false_eviction"],
                    "false_retention": row["false_retention"],
                    "delayed_utility": row["delayed_utility"],
                    "useful_per_write": row["useful_per_write"],
                    "useful_per_occupied_byte": row["useful_per_occupied_byte"],
                    "n_occupied_end": row["n_occupied_end"],
                    "typed_episodic": row["typed_episodic"],
                    "typed_schema": row["typed_schema"],
                    "typed_provenance": row["typed_provenance"],
                    "typed_rule": row["typed_rule"],
                }
            )
            curve_rows.append(
                {
                    "policy": name,
                    "partition": row["partition"],
                    "seed": row["seed"],
                    "template": row["template"],
                    "utility": row["utility"],
                    "delayed_utility": row["delayed_utility"],
                    "false_eviction": row["false_eviction"],
                    "n_occupied_end": row["n_occupied_end"],
                }
            )
            for write in row["writes"]:
                write_rows.append({"policy": name, **write})

    learned_summary = next(s for s in summaries if s["policy"] == "learned")
    simple_best = best_simple_policy(summaries)
    leak = identity_correlations([r for r in write_rows if r["policy"] == "learned"])
    identity_ok = (
        leak["admit_vs_answer_token"] <= cfg.thresholds.max_identity_abs_corr
        and leak["admit_vs_cue_token"] <= cfg.thresholds.max_identity_abs_corr
    )
    cap = int(cfg.retention_operator.capacity_slots)
    occupancy_ok = all(
        int(r["n_occupied_end"]) <= cap + cfg.thresholds.max_occupied_over_capacity
        for r in baseline_rows
    )
    hidden = chassis.hidden_carrier_scan()
    hidden_ok = not hidden

    phase_c = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    s_off = build_chassis(
        phase_c.chassis,
        decoder=chassis.decoder,
        writer_spec=phase_c.writer,
        consolidator_spec=phase_c.consolidator,
    )
    _load_f04_static(s_off, f04_checkpoint_dir())
    regression = _f03_basic_binding_regression(s_off, phase_c)
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    canary = _oracle_canary(s_off, phase_e)
    no_pressure_ok = bool(regression["passed"]) and bool(canary["passed"])

    learned_ok = learned_beats_simple(
        learned_summary,
        simple_best,
        min_lift=cfg.thresholds.learned_min_lift_vs_best_simple,
    )
    learned_earned = learned_ok and identity_ok and occupancy_ok and no_pressure_ok and hidden_ok
    selected = "learned" if learned_earned else str(simple_best["policy"])
    experiment_ok = occupancy_ok and no_pressure_ok and hidden_ok and identity_ok
    status = "PASS" if experiment_ok else "FAIL"

    census = census_state(chassis.state, undeclared=hidden)
    census.hidden_carrier_scan = "PASS" if hidden_ok else "FAIL"

    _write_csv(out / "baselines.csv", baseline_rows)
    _write_csv(out / "write_rate.csv", write_rows)
    _write_csv(out / "retention_curves.csv", curve_rows)
    write_json(out / "training_curves.json", {"epochs": curves})
    save_file(learned_adm.state_dict_cpu(), str(out / ADMISSION_WEIGHTS_NAME))
    save_file(learned_ret.state_dict_cpu(), str(out / RETENTION_WEIGHTS_NAME))
    ckpt_dir = artifacts_dir() / "checkpoints" / F07_CHECKPOINT
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "static_modules").mkdir(parents=True, exist_ok=True)
    save_file(
        learned_adm.state_dict_cpu(), str(ckpt_dir / "static_modules" / ADMISSION_WEIGHTS_NAME)
    )
    save_file(
        learned_ret.state_dict_cpu(), str(ckpt_dir / "static_modules" / RETENTION_WEIGHTS_NAME)
    )
    write_json(
        ckpt_dir / "metadata.json",
        {
            "checkpoint_name": F07_CHECKPOINT,
            "work_package": "F07",
            "learned_earned": learned_earned,
            "selected_policy": selected,
            "inherited_from": "F06_fallback_E_Cpsi_S_v1",
            "r_earned": False,
            "r_active": False,
        },
    )

    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    summary = {
        "status": status,
        "work_package": "F07",
        "learned_earned": learned_earned,
        "selected_policy": selected,
        "selected_is_learned": selected == "learned",
        "inherited_checkpoint": cfg.f06_fallback_checkpoint,
        "inherited_handoff": str(fallback_config_path().relative_to(repo_root())),
        "r_earned": False,
        "r_active": False,
        "enable_trust_gate": False,
        "capacity_slots": cap,
        "n_slots": cfg.chassis.episodic.n_slots,
        "summaries": summaries,
        "learned": learned_summary,
        "best_simple": simple_best,
        "learned_lift_vs_best_simple": float(learned_summary["utility"])
        - float(simple_best["utility"]),
        "identity_correlations": leak,
        "identity_ok": identity_ok,
        "occupancy_ok": occupancy_ok,
        "feature_names": list(ADMISSION_FEATURE_NAMES),
        "f03_regression": regression,
        "oracle_canary": canary,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
            "logical_bytes_by_class": census.logical_bytes_by_class,
            "hidden_carrier_scan": census.hidden_carrier_scan,
            "undeclared": census.undeclared,
        },
        "device": cfg.chassis.backbone.device,
        "dtype": cfg.chassis.backbone.dtype,
        "model_id": cfg.chassis.backbone.model_id,
        "revision": cfg.chassis.backbone.revision,
        "wall_time_s": wall,
        "peak_alloc_bytes": peak,
        "tbptt_horizon": tbptt.horizon,
        "p_sep_enabled": False,
        "state_hash": hash_state(chassis.state),
        "external_archive": False,
    }
    write_json(out / "summary.json", summary)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F07",
                description=(
                    "admission/retention under capacity pressure "
                    f"(status={status}; learned_earned={learned_earned}; selected={selected})"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                throughput_tokens_per_s=0.0,
                failed_run=status != "PASS",
            )
        )
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "retention_curves.csv",
            "write_rate.csv",
            "baselines.csv",
            "training_curves.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    for weights in (ADMISSION_WEIGHTS_NAME, RETENTION_WEIGHTS_NAME):
        if (out / weights).is_file():
            records.append(file_record(out / weights, git_tracked=False))
    write_manifest(
        out / "manifest.json",
        records,
        work_package="F07",
        status=status,
        learned_earned=learned_earned,
        selected_policy=selected,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full train-retention")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_retention.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F07"))
    args = parser.parse_args(argv or [])
    summary = run_f07(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] == "PASS",
                "status": summary["status"],
                "learned_earned": summary["learned_earned"],
                "selected_policy": summary["selected_policy"],
            }
        )
    )
    return 0 if summary["status"] == "PASS" else 1
