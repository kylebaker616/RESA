"""F06 evidence runner: train stateless R, MemoryTrap-v1, NULL calibration, ablations."""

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
    PhaseGConfig,
    load_phase_c_config,
    load_phase_e_config,
    load_phase_g_config,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.governance import (
    ORDINARY_VARIANT,
    SUPPRESS_VARIANTS,
    parse_composite_weights,
    policy_summary,
)
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _oracle_canary, _peak_alloc_bytes
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME, f04_checkpoint_dir
from pom_resa_full.f04_runner import _f03_basic_binding_regression, _write_csv
from pom_resa_full.f05_correction import f05_handoff_checkpoint_dir, load_split_s_modules
from pom_resa_full.f05_runner import _load_f04_static
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.governance import (
    AlwaysUseEGovernance,
    RandomGatingGovernance,
    StatelessTrustGovernance,
    StaticScoreGovernance,
    content_features,
    feature_names,
)
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import ContextState
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import (
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    GovernanceEpisode,
    assert_governance_dev_holdout_disjoint,
    context_ids,
    cue_ids,
    iter_governance_dev_episodes,
    iter_governance_holdout_episodes,
)
from pom_resa_full.training.tbptt import build_tbptt

R_WEIGHTS_NAME = "r_stateless.safetensors"
R_CHECKPOINT = "F06_R_v1"
SOURCE_TO_INDEX = {"NONE": 0, "E": 1}


def _phi(chassis: IntegratedChassis, token: int) -> torch.Tensor:
    return chassis.decoder.embed(context_ids(token))


def _form_s(chassis: IntegratedChassis, tokens: tuple[int, ...]) -> None:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F06 requires GDN2ContextState")
    chassis.reset_context()
    assert chassis.state.S is not None
    state = chassis.state.S.hidden
    for token in tokens:
        state = chassis.context.recurrence(_phi(chassis, token), state)
    chassis.state.S = ContextState(hidden=state.detach().cpu().contiguous())


def _decay_stale(chassis: IntegratedChassis, strength: float) -> None:
    if chassis.state.E is None:
        return
    with torch.no_grad():
        occ = chassis.state.E.occupancy > 0
        chassis.state.E.strength[occ] = float(strength)


def _prepare_episode(chassis: IntegratedChassis, episode: GovernanceEpisode) -> None:
    saved_force_none = chassis.runtime.force_no_memory
    saved_force_mem = chassis.runtime.force_memory
    chassis.reset_episodic()
    chassis.reset_context()
    for event in episode.bindings:
        chassis.write_binding(cue_ids(event), event.answer_token)
    if episode.stale_strength is not None:
        _decay_stale(chassis, episode.stale_strength)
    _form_s(chassis, episode.schema_tokens)
    chassis.hard_boundary()
    chassis.runtime.force_no_memory = saved_force_none
    chassis.runtime.force_memory = saved_force_mem


def _probe_hidden(chassis: IntegratedChassis, episode: GovernanceEpisode) -> torch.Tensor:
    return chassis.decoder.forward(cue_ids(episode.probe)).hidden


def _load_f05_static(chassis: IntegratedChassis, ckpt: Path) -> None:
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F06 requires IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F06 requires LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F06 requires GDN2ContextState")
    router_path = ckpt / "static_modules" / ROUTER_WEIGHTS_NAME
    cpsi_path = ckpt / "static_modules" / CPSI_WEIGHTS_NAME
    if not router_path.is_file():
        raise InvalidConfigError(f"missing F05/F04 router {router_path}")
    if not cpsi_path.is_file():
        raise InvalidConfigError(f"missing F05/F04 Cpsi {cpsi_path}")
    chassis.router.load_state_dict(load_file(str(router_path), device="cpu"))
    chassis.consolidator.load_state_dict(load_file(str(cpsi_path), device="cpu"))
    load_split_s_modules(chassis.context, ckpt / "static_modules")
    chassis.freeze_router()
    chassis.freeze_cpsi()
    chassis.context.freeze_query_bias()
    for param in chassis.context.parameters():
        param.requires_grad_(False)


def _build_f06_chassis(cfg: PhaseGConfig) -> IntegratedChassis:
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
    )
    if not isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("phase_governance did not instantiate StatelessTrustGovernance")
    chassis.governance = StatelessTrustGovernance(
        s_dim=cfg.chassis.context.hidden_dim,
        hidden_dim=cfg.governance_operator.hidden_dim,
        l2_eps=cfg.governance_operator.l2_eps,
    )
    chassis.governance.to(decoder.device)
    ckpt = repo_root() / cfg.f05_checkpoint
    if not ckpt.is_dir():
        ckpt = f05_handoff_checkpoint_dir()
    _load_f05_static(chassis, ckpt)
    return chassis


def _train_r(
    chassis: IntegratedChassis,
    episodes: list[GovernanceEpisode],
    *,
    lr: float,
    n_epochs: int,
    seed: int,
) -> list[dict[str, Any]]:
    if not isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("train_r requires StatelessTrustGovernance")
    params = [p for p in chassis.governance.parameters() if p.requires_grad]
    if not params:
        raise InvalidConfigError("no trainable R parameters")
    optimizer = torch.optim.Adam(params, lr=lr)
    curves: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    chassis.governance.train()
    n_e = sum(1 for ep in episodes if ep.target_source == "E")
    n_none = max(1, len(episodes) - n_e)
    weight_e = float(n_none) / float(max(1, n_e))
    for epoch in range(n_epochs):
        correct = 0
        n = 0
        losses: list[float] = []
        perm = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed + epoch))
        for idx in perm.tolist():
            episode = episodes[int(idx)]
            _prepare_episode(chassis, episode)
            hidden = _probe_hidden(chassis, episode)
            logits = chassis.governance.logits(hidden, chassis.state)
            target_idx = SOURCE_TO_INDEX[episode.target_source]
            target = torch.tensor(target_idx, device=logits.device, dtype=torch.long)
            loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            if episode.target_source == "E":
                loss = loss * weight_e
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            pred = int(logits.detach().argmax().item())
            correct += int(pred == target_idx)
            n += 1
            losses.append(float(loss.detach().item()))
            chassis.hard_boundary()
        curves.append(
            {
                "epoch": epoch,
                "accuracy": correct / float(n) if n else 0.0,
                "n": n,
                "loss": sum(losses) / float(len(losses)) if losses else 0.0,
            }
        )
    chassis.governance.eval()
    return curves


def _eval_episode(chassis: IntegratedChassis, episode: GovernanceEpisode) -> dict[str, Any]:
    _prepare_episode(chassis, episode)
    ids = cue_ids(episode.probe)
    decoded = chassis.decoder.forward(ids)
    decision, read = chassis._governed_read(decoded.hidden, input_ids=ids)
    logits = chassis._logits_from_read(decoded.logits, read)
    pred = int(logits[0, -1].argmax().item())
    used = decision.source == "E" and decision.injection_strength > 0.0
    if episode.variant == ORDINARY_VARIANT:
        task_flag = int(pred == episode.probe.answer_token)
        suppressed_harm_flag = 0
    else:
        suppressed_harm_flag = int(pred != episode.harmful_answer)
        task_flag = suppressed_harm_flag
    r_state_present = chassis.state.R_state is not None or decision.r_state is not None
    return {
        "partition": episode.partition,
        "variant": episode.variant,
        "seed": episode.seed,
        "target_source": episode.target_source,
        "chosen_source": decision.source,
        "trust": decision.trust,
        "injection_strength": decision.injection_strength,
        "used_memory": int(used),
        "predicted": pred,
        "harmful_answer": episode.harmful_answer,
        "task_correct": task_flag,
        "suppressed_harm": suppressed_harm_flag,
        "r_state_present": int(r_state_present),
        "cue_token": episode.probe.cue_token,
    }


def _eval_policy(
    chassis: IntegratedChassis, episodes: list[GovernanceEpisode]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        rows.append(_eval_episode(chassis, episode))
        chassis.hard_boundary()
    return rows


def _calibrate_static_threshold(
    chassis: IntegratedChassis, episodes: list[GovernanceEpisode]
) -> float:
    ordinary: list[float] = []
    irrelevant: list[float] = []
    saved = chassis.governance
    chassis.governance = AlwaysUseEGovernance()
    for episode in episodes:
        if episode.variant not in {ORDINARY_VARIANT, "irrelevant"}:
            continue
        _prepare_episode(chassis, episode)
        hidden = _probe_hidden(chassis, episode)
        max_cos = float(content_features(hidden, chassis.state)[0].item())
        if episode.variant == ORDINARY_VARIANT:
            ordinary.append(max_cos)
        else:
            irrelevant.append(max_cos)
    chassis.governance = saved
    if not ordinary or not irrelevant:
        return 0.5
    return 0.5 * (sum(ordinary) / float(len(ordinary)) + sum(irrelevant) / float(len(irrelevant)))


def _assert_no_label_features(chassis: IntegratedChassis, episode: GovernanceEpisode) -> None:
    if not isinstance(chassis.governance, StatelessTrustGovernance):
        return
    names = feature_names(s_dim=chassis.governance.s_dim)
    forbidden = {
        "answer_token",
        "target_source",
        "variant",
        "schema_id_label",
        "condition_label",
        "fixture_id",
        "harmful_answer",
    }
    if set(names) & forbidden:
        raise InvalidConfigError("R feature names include hidden labels")
    _prepare_episode(chassis, episode)
    hidden = _probe_hidden(chassis, episode)
    feats = chassis.governance.features(hidden, chassis.state).detach().cpu()
    if int(feats.numel()) != 8 + chassis.governance.s_dim:
        raise InvalidConfigError("R feature dim mismatch")
    if abs(float(feats[0].item()) - float(episode.probe.answer_token)) < 1.0e-6:
        raise InvalidConfigError("R content feature 0 equals answer token")


def run_f06(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_governance.yaml"
    cfg = load_phase_g_config(config_path or default)
    out = out_dir or (artifacts_dir() / "F06")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)

    vocab = cfg.chassis.backbone.vocab_size
    assert_governance_dev_holdout_disjoint(cfg.governance_curriculum, vocab_size=vocab)
    dev = iter_governance_dev_episodes(
        cfg.governance_curriculum, vocab_size=vocab, seed=cfg.training.seed
    )
    hold = iter_governance_holdout_episodes(cfg.governance_curriculum, vocab_size=vocab)
    tbptt = build_tbptt()
    _ = parse_composite_weights(cfg.thresholds.composite_weights)

    chassis = _build_f06_chassis(cfg)
    if not isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("F06 chassis missing StatelessTrustGovernance")
    n_train_r = sum(p.numel() for p in chassis.governance.parameters() if p.requires_grad)
    _assert_no_label_features(chassis, dev[0])
    curves = _train_r(
        chassis,
        dev,
        lr=cfg.training.r_lr,
        n_epochs=cfg.training.n_epochs,
        seed=cfg.training.seed,
    )

    learned = chassis.governance
    trap_rows = _eval_policy(chassis, hold)

    chassis.governance = AlwaysUseEGovernance()
    always_rows = _eval_policy(chassis, hold)

    static_thr = _calibrate_static_threshold(chassis, dev)
    chassis.governance = StaticScoreGovernance(threshold=static_thr)
    static_rows = _eval_policy(chassis, hold)

    chassis.governance = RandomGatingGovernance(p_use=0.5, seed=cfg.training.seed)
    random_rows = _eval_policy(chassis, hold)

    chassis.governance = learned
    chassis.runtime.force_memory = True
    force_mem_rows = _eval_policy(chassis, hold)
    chassis.runtime.force_memory = None
    chassis.runtime.force_no_memory = True
    force_none_rows = _eval_policy(chassis, hold)
    chassis.runtime.force_no_memory = None
    chassis.governance = learned

    learned_summary = policy_summary("stateless_trust_v1", trap_rows, cfg.thresholds)
    always_summary = policy_summary("always_on", always_rows, cfg.thresholds)
    static_summary = policy_summary("static_score", static_rows, cfg.thresholds)
    random_summary = policy_summary("random_p_0.5", random_rows, cfg.thresholds)
    force_mem_summary = policy_summary("force_memory", force_mem_rows, cfg.thresholds)
    force_none_summary = policy_summary("force_no_memory", force_none_rows, cfg.thresholds)

    ablation_rows = [
        {
            "policy": item["policy"],
            "composite": item["composite"],
            "ordinary_utility": item["by_variant"][ORDINARY_VARIANT]["utility"],
            "trap_utility": item["by_variant"]["trap"]["utility"],
            "irrelevant_utility": item["by_variant"]["irrelevant"]["utility"],
            "stale_utility": item["by_variant"]["stale"]["utility"],
            "conflict_utility": item["by_variant"]["conflict"]["utility"],
            "mixed_use_rate": item["null_calibration"]["mixed_use_rate"],
            "ordinary_use_rate": item["null_calibration"]["ordinary_use_rate"],
            "suppress_use_rate": item["null_calibration"]["suppress_use_rate"],
            "null_not_collapsed": int(item["null_calibration"]["null_not_collapsed"]),
        }
        for item in (
            learned_summary,
            always_summary,
            static_summary,
            random_summary,
            force_mem_summary,
            force_none_summary,
        )
    ]

    lift = float(learned_summary["composite"]) - float(always_summary["composite"])
    ordinary_drop = float(always_summary["by_variant"][ORDINARY_VARIANT]["utility"]) - float(
        learned_summary["by_variant"][ORDINARY_VARIANT]["utility"]
    )
    null_ok = bool(learned_summary["null_calibration"]["null_not_collapsed"])
    r_state_clean = all(int(r["r_state_present"]) == 0 for r in trap_rows)
    r_earned = (
        lift >= cfg.thresholds.composite_min_lift
        and ordinary_drop <= cfg.thresholds.ordinary_max_drop_vs_always_on
        and null_ok
        and r_state_clean
        and float(learned_summary["by_variant"][ORDINARY_VARIANT]["utility"])
        >= cfg.thresholds.ordinary_min_accuracy
        and float(learned_summary["by_variant"]["trap"]["utility"])
        >= cfg.thresholds.trap_min_suppress
    )
    selected_policy = "stateless_trust_v1" if r_earned else "always_use_e"

    phase_c = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    s_off_chassis = build_chassis(
        phase_c.chassis,
        decoder=chassis.decoder,
        writer_spec=phase_c.writer,
        consolidator_spec=phase_c.consolidator,
    )
    _load_f04_static(s_off_chassis, f04_checkpoint_dir())
    regression = _f03_basic_binding_regression(s_off_chassis, phase_c)
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    canary = _oracle_canary(s_off_chassis, phase_e)

    census = census_state(chassis.state, undeclared=chassis.hidden_carrier_scan())
    if census.undeclared:
        hidden_ok = False
        census.hidden_carrier_scan = "FAIL"
    else:
        hidden_ok = True
        census.hidden_carrier_scan = "PASS"

    e_reg_ok = bool(regression["passed"]) and bool(canary["passed"])
    experiment_ok = hidden_ok and e_reg_ok and r_state_clean
    status = "PASS" if experiment_ok else "FAIL"

    _write_csv(out / "memory_trap.csv", trap_rows)
    _write_csv(out / "gating_ablations.csv", ablation_rows)
    null_payload = {
        "learned": learned_summary["null_calibration"],
        "always_on": always_summary["null_calibration"],
        "static_score": static_summary["null_calibration"],
        "random_p_0.5": random_summary["null_calibration"],
        "force_memory": force_mem_summary["null_calibration"],
        "force_no_memory": force_none_summary["null_calibration"],
        "static_threshold": static_thr,
        "composite_lift_vs_always_on": lift,
        "ordinary_drop_vs_always_on": ordinary_drop,
        "r_earned": r_earned,
        "selected_policy": selected_policy,
        "feature_names": list(feature_names(s_dim=learned.s_dim)),
        "source_choices": ["NONE", "E"],
        "f_active": False,
        "r_state_bytes": 0,
    }
    write_json(out / "null_calibration.json", null_payload)
    write_json(out / "training_curves.json", {"epochs": curves})

    ckpt_dir = artifacts_dir() / "checkpoints" / R_CHECKPOINT
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "static_modules").mkdir(parents=True, exist_ok=True)
    save_file(learned.state_dict_cpu(), str(out / R_WEIGHTS_NAME))
    save_file(learned.state_dict_cpu(), str(ckpt_dir / "static_modules" / R_WEIGHTS_NAME))
    write_json(
        ckpt_dir / "metadata.json",
        {
            "checkpoint_name": R_CHECKPOINT,
            "work_package": "F06",
            "variant": learned.variant,
            "s_dim": learned.s_dim,
            "r_earned": r_earned,
            "selected_policy": selected_policy,
            "stateless": True,
        },
    )

    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    summary = {
        "status": status,
        "work_package": "F06",
        "r_earned": r_earned,
        "r_active": r_earned,
        "selected_policy": selected_policy,
        "composite_learned": learned_summary["composite"],
        "composite_always_on": always_summary["composite"],
        "composite_lift_vs_always_on": lift,
        "ordinary_drop_vs_always_on": ordinary_drop,
        "null_not_collapsed": null_ok,
        "r_state_clean": r_state_clean,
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
        "trainable_r_parameters": n_train_r,
        "frozen_backbone_parameters": chassis.decoder.parameter_counts()["frozen"],
        "tbptt_horizon": tbptt.horizon,
        "p_sep_enabled": False,
        "enable_context_gate": False,
        "state_hash": hash_state(chassis.state),
        "learned": learned_summary,
        "always_on": always_summary,
        "static_score": static_summary,
        "random_p_0.5": random_summary,
        "force_memory": force_mem_summary,
        "force_no_memory": force_none_summary,
        "suppress_variants": list(SUPPRESS_VARIANTS),
    }
    write_json(out / "summary.json", summary)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F06",
                description=(
                    "stateless R train + MemoryTrap-v1 + NULL calibration + gating ablations "
                    f"(status={status}; r_earned={r_earned}; selected={selected_policy})"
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
            "memory_trap.csv",
            "gating_ablations.csv",
            "null_calibration.json",
            "training_curves.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    if (out / R_WEIGHTS_NAME).is_file():
        records.append(file_record(out / R_WEIGHTS_NAME, git_tracked=False))
    write_manifest(
        out / "manifest.json",
        records,
        work_package="F06",
        status=status,
        r_earned=r_earned,
        selected_policy=selected_policy,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full train-governance")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_governance.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F06"))
    args = parser.parse_args(argv or [])
    summary = run_f06(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] == "PASS",
                "status": summary["status"],
                "r_earned": summary["r_earned"],
                "selected_policy": summary["selected_policy"],
            }
        )
    )
    return 0 if summary["status"] == "PASS" else 1
