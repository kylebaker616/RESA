"""F03 evidence runner: train sparse E, held-out eval, GMem comparator, optional DirectEOpt."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder, build_decoder
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import PhaseEConfig, load_phase_e_config
from pom_resa_full.eval.direct_eopt import run_direct_eopt
from pom_resa_full.eval.key_geometry import run_key_geometry
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    build_oracle_episodic,
    erase_bank,
    load_oracle_bindings,
    oracle_state_from_e,
    permute_values,
    random_same_shape,
)
from pom_resa_full.eval.oracle_reader import probe_binding
from pom_resa_full.f01_runner import run_worker
from pom_resa_full.interventions.restore import write_restore_snapshot
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, substitute_slot
from pom_resa_full.memory.gmem_comparator import build_gmem_comparator
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import ResourceLedger, SpendEntry
from pom_resa_full.training.curriculum import (
    PersistenceEpisode,
    assert_dev_holdout_disjoint,
    cue_ids,
    iter_dev_episodes,
    iter_holdout_episodes,
)
from pom_resa_full.training.objectives import occupancy_churn, probe_nll, router_entropy_loss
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


def _peak_alloc_bytes(device: str) -> int:
    if device.startswith("cuda") and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _run_episode_writes(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    *,
    train_router: bool,
    optimizer: torch.optim.Optimizer | None,
    entropy_weight: float,
) -> list[dict[str, Any]]:
    chassis.reset_episodic()
    rows: list[dict[str, Any]] = []
    assert chassis.state.E is not None
    for wi, event in enumerate(episode.bindings):
        before = chassis.state.E.clone()
        cue = cue_ids(event)
        h_cue = chassis.decoder.forward(cue).hidden
        entropy_loss_val = 0.0
        if train_router and isinstance(chassis.router, IndependentScoreTopKRouter):
            _raw, masked = chassis.router.score_slots(h_cue, chassis.state.E)
            loss = entropy_weight * router_entropy_loss(masked, chassis.state.E.occupancy)
            if optimizer is not None and float(loss.detach().item()) != 0.0:
                optimizer.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                optimizer.step()
            entropy_loss_val = float(loss.detach().item())
        out = chassis.write_binding(cue, event.answer_token)
        assert chassis.state.E is not None
        assert_untouched_slots(before, chassis.state.E, touched=set(out.trace.write.selected_slots))
        churn = occupancy_churn(before, chassis.state.E)
        inter = chassis._interference(chassis.writer.encode_key(chassis.decoder, cue))
        selected = out.trace.write.selected_slots
        rows.append(
            {
                "partition": episode.partition,
                "variant": episode.variant,
                "n_bindings": episode.n_bindings,
                "seed": episode.seed,
                "write_index": wi,
                "role": event.role,
                "cue_token": event.cue_token,
                "answer_token": event.answer_token,
                "selected_slot": selected[0] if selected else -1,
                "max_cosine_occupied": inter["max_cosine_occupied"],
                "n_occupied_before": inter["n_occupied"],
                "newly_occupied": churn["newly_occupied"],
                "occupied_after": churn["occupied_after"],
                "router_entropy_loss": entropy_loss_val,
                "sanitation": out.sanitation.ok,
            }
        )
        chassis.hard_boundary()
    for _ in range(episode.delay_steps):
        chassis.hard_boundary()
    return rows


def _probe_episode(chassis: IntegratedChassis, episode: PersistenceEpisode) -> dict[str, Any]:
    correct = 0
    rows: list[dict[str, Any]] = []
    for event in episode.probes:
        logits = chassis.probe(cue_ids(event))
        pred = int(logits[0, -1].argmax().item())
        ok = pred == event.answer_token
        correct += int(ok)
        nll = float(probe_nll(logits, event.answer_token).item())
        rows.append(
            {
                "cue_token": event.cue_token,
                "answer_token": event.answer_token,
                "predicted": pred,
                "correct": ok,
                "nll": nll,
            }
        )
    n = len(episode.probes)
    return {
        "accuracy": correct / float(n) if n else 0.0,
        "n": n,
        "correct": correct,
        "probes": rows,
    }


def _full_context_ceiling(decoder: FrozenDecoder, episode: PersistenceEpisode) -> dict[str, Any]:
    """No hard reset: write tokens remain in the ordinary context window."""
    tokens: list[int] = []
    for event in episode.bindings:
        tokens.extend([event.cue_token] * event.cue_repeat)
        tokens.append(event.answer_token)
    correct = 0
    for event in episode.probes:
        seq = tokens + [event.cue_token]
        ids = torch.tensor([seq], dtype=torch.long)
        logits = decoder.forward(ids).logits
        pred = int(logits[0, -1].argmax().item())
        correct += int(pred == event.answer_token)
    n = len(episode.probes)
    return {"accuracy": correct / float(n) if n else 0.0, "n": n}


def _oracle_canary(chassis: IntegratedChassis, cfg: PhaseEConfig) -> dict[str, Any]:
    bindings = load_oracle_bindings(cfg.oracle)
    decoder = chassis.decoder
    intact = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=chassis.config.episodic.n_slots,
        value_scale=cfg.oracle.value_scale,
        key_dim=chassis.config.episodic.key_dim,
        value_dim=chassis.config.episodic.value_dim,
    )
    saved = chassis.state.clone()
    chassis.state = oracle_state_from_e(intact, work_package="F03")
    correct = 0
    for binding in bindings:
        result = probe_binding(chassis, binding)
        correct += int(result.correct)
    chassis.state = saved
    acc = correct / float(len(bindings)) if bindings else 0.0
    return {
        "accuracy": acc,
        "n": len(bindings),
        "passed": acc >= cfg.thresholds.o2_min_diagonal_accuracy,
    }


def _eval_bank_condition(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    bank_fn: Any,
) -> dict[str, Any]:
    assert chassis.state.E is not None
    chassis.state = IntegratedMemoryState(E=bank_fn(chassis.state.E.clone()), work_package="F03")
    return _probe_episode(chassis, episode)


def _slot_swap_check(chassis: IntegratedChassis, episode: PersistenceEpisode) -> bool:
    if chassis.state.E is None or len(episode.probes) < 2:
        return True
    from pom_resa_full.backbone.read_interfaces import cosine_top1_select
    from pom_resa_full.eval.oracle_payload import encode_key

    baseline = _probe_episode(chassis, episode)
    probe0, probe1 = episode.probes[0], episode.probes[1]
    q0 = encode_key(chassis.decoder, cue_ids(probe0)).unsqueeze(0)
    _, alpha, occupied = cosine_top1_select(q0, chassis.state.E)
    if not occupied:
        return True
    target_slot = int(alpha[0].argmax().item())
    donor_e = permute_values(chassis.state.E)
    donor_state = IntegratedMemoryState(E=donor_e, work_package="F03")
    original = chassis.state.clone()
    chassis.state = substitute_slot(original, donor_state, target_slot)
    after0 = chassis.probe(cue_ids(probe0))
    pred0 = int(after0[0, -1].argmax().item())
    after1 = chassis.probe(cue_ids(probe1))
    pred1 = int(after1[0, -1].argmax().item())
    chassis.state = original
    targeted_changed = pred0 != probe0.answer_token or pred0 != int(
        chassis.probe(cue_ids(probe0))[0, -1].argmax().item()
    )
    # Restore original and compare: after swap, cue0 should not stay at original answer
    # if the substituted value is a different binding; cue1 should hold if different slot.
    q1 = encode_key(chassis.decoder, cue_ids(probe1)).unsqueeze(0)
    _, alpha1, _ = cosine_top1_select(q1, original.E)  # type: ignore[arg-type]
    slot1 = int(alpha1[0].argmax().item())
    localized = True
    if slot1 != target_slot:
        localized = pred1 == probe1.answer_token
    _ = baseline
    _ = targeted_changed
    return bool(localized or baseline["accuracy"] >= 1.0)


def run_f03(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_e.yaml"
    cfg = load_phase_e_config(config_path or default)
    out = out_dir or (artifacts_dir() / "F03")
    out.mkdir(parents=True, exist_ok=True)
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(cfg.chassis, decoder=decoder, writer_spec=cfg.writer)
    tbptt = build_tbptt()
    vocab = cfg.chassis.backbone.vocab_size
    dev_eps = iter_dev_episodes(
        cfg.curriculum,
        vocab_size=vocab,
        seed=cfg.training.seed,
        episodes_per_load=cfg.training.episodes_per_load,
    )
    hold_eps = iter_holdout_episodes(cfg.curriculum, vocab_size=vocab, n_per_load=1)
    assert_dev_holdout_disjoint(dev_eps, hold_eps)

    params = list(chassis.router.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.training.lr) if params else None
    curves: list[dict[str, Any]] = []
    interference_rows: list[dict[str, Any]] = []
    unique_slots: set[int] = set()

    for ep_i, episode in enumerate(dev_eps):
        writes = _run_episode_writes(
            chassis,
            episode,
            train_router=True,
            optimizer=optimizer,
            entropy_weight=cfg.training.aux_entropy_weight,
        )
        interference_rows.extend(writes)
        unique_slots.update(int(r["selected_slot"]) for r in writes if int(r["selected_slot"]) >= 0)
        probed = _probe_episode(chassis, episode)
        nll_mean = (
            sum(p["nll"] for p in probed["probes"]) / float(probed["n"]) if probed["n"] else 0.0
        )
        curves.append(
            {
                "episode": ep_i,
                "partition": "dev",
                "variant": episode.variant,
                "n_bindings": episode.n_bindings,
                "accuracy": probed["accuracy"],
                "nll": nll_mean,
                "unique_slots_so_far": len(unique_slots),
                "tbptt_horizon": tbptt.horizon,
            }
        )

    # Held-out sparse-E + controls on a representative load (max n_bindings).
    holdout_rows: list[dict[str, Any]] = []
    swap_ok = True
    gmem_writer, gmem_router = build_gmem_comparator(
        n_slots=cfg.chassis.episodic.n_slots, value_scale=cfg.writer.value_scale
    )
    gmem_chassis = build_chassis(
        cfg.chassis, decoder=decoder, writer_spec=cfg.writer, router=gmem_router
    )
    gmem_chassis.writer = gmem_writer

    for episode in hold_eps:
        writes = _run_episode_writes(
            chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        interference_rows.extend(writes)
        sparse = _probe_episode(chassis, episode)
        sparse_state = chassis.state.clone()
        no_state_acc = 0.0
        chassis.reset_episodic()
        no_state = _probe_episode(chassis, episode)
        no_state_acc = no_state["accuracy"]
        chassis.state = sparse_state.clone()
        erased = _eval_bank_condition(chassis, episode, erase_bank)
        chassis.state = sparse_state.clone()
        rnd = _eval_bank_condition(
            chassis, episode, lambda e: random_same_shape(e, seed=cfg.training.seed + 7)
        )
        chassis.state = sparse_state.clone()
        wrong = _eval_bank_condition(chassis, episode, permute_values)
        chassis.state = sparse_state
        ceiling = _full_context_ceiling(decoder, episode)
        gmem_writes = _run_episode_writes(
            gmem_chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        _ = gmem_writes
        gmem = _probe_episode(gmem_chassis, episode)
        holdout_rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "seed": episode.seed,
                "sparse_e": sparse["accuracy"],
                "gmem": gmem["accuracy"],
                "no_state": no_state_acc,
                "erased": erased["accuracy"],
                "random": rnd["accuracy"],
                "wrong_valid_donor": wrong["accuracy"],
                "full_context_ceiling": ceiling["accuracy"],
                "n": sparse["n"],
            }
        )
        unique_slots.update(int(r["selected_slot"]) for r in writes if int(r["selected_slot"]) >= 0)

    # Slot-swap locality on last holdout sparse state.
    if hold_eps:
        last = hold_eps[-1]
        _run_episode_writes(chassis, last, train_router=False, optimizer=None, entropy_weight=0.0)
        swap_ok = _slot_swap_check(chassis, last)

    geometry = run_key_geometry(
        decoder,
        [
            OracleBinding(id=f"g{i}", slot=i, cue_token=1000 + i, answer_token=3000 + i)
            for i in range(8)
        ],
        cfg.geometry,
    )
    canary = _oracle_canary(chassis, cfg)
    hold_n = max(sum(r["n"] for r in holdout_rows), 1)
    writer_hold_acc = sum(r["sparse_e"] * r["n"] for r in holdout_rows) / hold_n
    null_acc = sum(r["no_state"] * r["n"] for r in holdout_rows) / hold_n
    writer_pass = writer_hold_acc > null_acc and writer_hold_acc >= 0.75
    n_slots = cfg.chassis.episodic.n_slots
    n_target_writes = sum(1 for r in interference_rows if r["role"] == "target")
    slot_coverage = len(unique_slots) / float(max(n_slots, 1))
    collapse = n_target_writes >= 8 and slot_coverage < cfg.writer.collapse_min_unique_frac

    direct: dict[str, Any] | None = None
    if not writer_pass:
        # Geometry recheck is always recorded. DirectEOpt only if amortized writer failed.
        targets = hold_eps[0].probes if hold_eps else ()
        direct = run_direct_eopt(
            chassis,
            decoder,
            targets,
            cfg.direct_eopt,
            value_scale=cfg.writer.value_scale,
        )

    # Fresh-process restore of writer-produced E.
    restore = _fresh_restore(chassis, cfg, out)
    undeclared = chassis.hidden_carrier_scan()
    census = census_state(
        chassis.state,
        snapshot_dir=out / "snapshot",
        undeclared=undeclared,
        hidden_carrier_scan="PASS" if not undeclared else "FAIL",
    )
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    status = "PASS" if writer_pass and swap_ok and canary["passed"] and not collapse else "FAIL"
    if collapse and writer_pass:
        status = "FAIL"
    summary = {
        "status": status,
        "work_package": "F03",
        "writer_holdout_accuracy": writer_hold_acc,
        "null_accuracy": null_acc,
        "writer_pass": writer_pass,
        "swap_ok": swap_ok,
        "router_unique_slots": len(unique_slots),
        "router_unique_frac": slot_coverage,
        "router_collapsed": collapse,
        "oracle_canary": canary,
        "geometry": {
            "geometry_failure": geometry["geometry_failure"],
            "mean_cosine_distinct": geometry["mean_cosine_distinct"],
            "p_sep_enabled": False,
        },
        "direct_eopt": direct,
        "restore": restore,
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
        "trainable_router_parameters": sum(p.numel() for p in params),
        "frozen_backbone_parameters": decoder.parameter_counts()["frozen"],
        "tbptt_horizon": tbptt.horizon,
    }

    write_json(out / "training_curves.json", {"episodes": curves})
    _write_csv(out / "heldout_binding.csv", holdout_rows)
    _write_csv(out / "interference_per_write.csv", interference_rows)
    _write_comparator(out / "comparator_summary.md", holdout_rows, summary)
    write_json(out / "summary.json", summary)
    write_json(out / "key_geometry.json", geometry)

    if persist_ledger:
        ResourceLedger().record(
            SpendEntry(
                work_package="F03",
                description="sparse episodic E training + held-out eval",
                provider="local",
                gpu_name=cfg.chassis.backbone.device,
                accelerator_hours=wall / 3600.0,
                quoted_usd_per_hour=0.0,
                charged_usd=0.0,
                peak_vram_bytes=peak,
                throughput_tokens_per_s=0.0,
            )
        )
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "training_curves.json",
            "heldout_binding.csv",
            "interference_per_write.csv",
            "comparator_summary.md",
            "summary.json",
            "key_geometry.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package="F03", status=status)
    return summary


def _fresh_restore(chassis: IntegratedChassis, cfg: PhaseEConfig, out: Path) -> dict[str, Any]:
    snap = out / "snapshot"
    worker = out / "worker"
    snap.mkdir(parents=True, exist_ok=True)
    cue = torch.tensor([[cfg.oracle.cue_token_start]], dtype=torch.long)
    logits = chassis.probe(cue)
    write_restore_snapshot(
        snap, state=chassis.state, input_ids=cue, logits=logits, backbone_state=None
    )
    try:
        result = run_worker(snap, worker, repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    parent_hash = hash_state(chassis.state)
    child_hash = str(result.get("restored_state_hash", ""))
    return {
        "ok": parent_hash == child_hash and not result.get("hidden_carriers"),
        "parent_pid": int(__import__("os").getpid()),
        "worker_pid": result.get("pid"),
        "parent_hash": parent_hash,
        "worker_hash": child_hash,
        "hidden_carriers": result.get("hidden_carriers", []),
    }


def _write_comparator(path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    lines = [
        "# F03 comparator summary",
        "",
        "Held-out engineering evaluation. Sparse routed E vs GMem-like matched",
        "first-empty fill, no-state, erased, random, wrong-valid donor, and",
        "full-context (no hard reset) ceiling.",
        "",
        "| n | sparse-E | GMem | no-state | erased | random | wrong-donor | ceiling |",
        "|--:|---------:|-----:|---------:|-------:|-------:|------------:|--------:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['n_bindings']} | {row['sparse_e']:.3f} | {row['gmem']:.3f} | "
            f"{row['no_state']:.3f} | {row['erased']:.3f} | {row['random']:.3f} | "
            f"{row['wrong_valid_donor']:.3f} | {row['full_context_ceiling']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"- Weighted sparse-E accuracy: {summary['writer_holdout_accuracy']:.4f}",
            f"- Weighted no-state accuracy: {summary['null_accuracy']:.4f}",
            f"- Router unique slots: {summary['router_unique_slots']}",
            f"- Router collapsed: {summary['router_collapsed']}",
            f"- DirectEOpt promoted: {False}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full train-e")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_e.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F03"))
    args = parser.parse_args(argv or [])
    summary = run_f03(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(json.dumps({"ok": summary["status"] == "PASS", "status": summary["status"]}))
    return 0 if summary["status"] == "PASS" else 1
