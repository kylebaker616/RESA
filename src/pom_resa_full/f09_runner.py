"""F09 evidence runner: NONE/E source arbitration, staged unfreeze, governance revisit.

Starts from the reviewed F08 fallback. F stays OFF. Failed F06 R weights are not
loaded. Holdout is not inspected until registration.json is written.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import (
    PhaseJointConfig,
    load_f08_fallback_config,
    load_phase_c_config,
    load_phase_e_config,
    load_phase_joint_config,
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
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME
from pom_resa_full.f04_runner import _f03_basic_binding_regression, _write_csv
from pom_resa_full.f05_correction import load_split_s_modules
from pom_resa_full.f06_correction import R_WEIGHTS_NAME, unresolved_governance_requirement
from pom_resa_full.f06_runner import (
    _assert_no_label_features,
    _calibrate_static_threshold,
    _eval_policy,
    _prepare_episode,
    _probe_hidden,
)
from pom_resa_full.f07_runner import ADMISSION_WEIGHTS_NAME, RETENTION_WEIGHTS_NAME
from pom_resa_full.f08_correction import (
    F06_GOVERNANCE_BLOCKER_SHA256,
    f06_governance_blocker_path,
    f09_may_treat_f_as_active,
    fallback_checkpoint_dir,
    fallback_config_path,
    verify_f06_governance_blocker_unchanged,
)
from pom_resa_full.memory.admission import AlwaysWriteAdmission, LearnedAdmission
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic, NoOpFastPlastic
from pom_resa_full.memory.governance import (
    AlwaysUseEGovernance,
    RandomGatingGovernance,
    SelectiveUseGovernance,
    StatelessTrustGovernance,
    StaticScoreGovernance,
    content_ok_target,
    context_ok_target,
    feature_names,
)
from pom_resa_full.memory.retention import LearnedRetention, RecencyRetention
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.serializer import load_state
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
from pom_resa_full.training.curriculum import (
    GovernanceEpisode,
    assert_governance_dev_holdout_disjoint,
    iter_governance_dev_episodes,
    iter_governance_holdout_episodes,
)
from pom_resa_full.training.stage_controller import (
    STAGE_CONTROLLER_ONLY,
    STAGE_JOINT,
    STAGE_SIDECAR,
    apply_stage,
)
from pom_resa_full.training.tbptt import build_tbptt

F08_FALLBACK_HANDOFF_SHA256 = "1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7"
R_F09_WEIGHTS_NAME = "r_selective_use.safetensors"
F09_CHECKPOINT = "F09_selective_use_v1"
STAGE_NAMES = (STAGE_CONTROLLER_ONLY, STAGE_SIDECAR, STAGE_JOINT)


def _s_readout_canary(chassis: IntegratedChassis) -> dict[str, Any]:
    if not isinstance(chassis.context, GDN2ContextState) or chassis.state.S is None:
        raise InvalidConfigError("S readout canary requires GDN2 and S")
    logits = chassis.context.readout.logits(chassis.state.S.hidden)
    pred = int(logits.argmax().item())
    return {"predicted": pred, "passed": pred == 0}


def _assert_inheritance(cfg: PhaseJointConfig) -> None:
    handoff_path = fallback_config_path()
    digest = sha256_file(handoff_path)
    if digest != F08_FALLBACK_HANDOFF_SHA256:
        raise InvalidConfigError(f"f08_fallback_handoff.yaml mutated: {digest}")
    if f09_may_treat_f_as_active(handoff_path):
        raise InvalidConfigError("F09 must not treat F as active")
    inherited = load_f08_fallback_config(handoff_path)
    if inherited.handoff.f_earned or inherited.handoff.f_active:
        raise InvalidConfigError("F09 must inherit f_earned/f_active false")
    if inherited.chassis.flags.enable_F:
        raise InvalidConfigError("F09 must inherit enable_F false")
    if cfg.chassis.flags.enable_F or cfg.chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError("phase_joint must keep F and E+F joint OFF")
    if cfg.chassis.flags.enable_context_gate:
        raise InvalidConfigError("phase_joint must keep enable_context_gate false")
    if cfg.f08_fallback_checkpoint != "artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1":
        raise InvalidConfigError("F09 must start from F08_fallback_E_Cpsi_S_v1")
    blocker_sha = verify_f06_governance_blocker_unchanged()
    if blocker_sha != F06_GOVERNANCE_BLOCKER_SHA256:
        raise InvalidConfigError("historical F06-C01 blocker mutated")
    payload = unresolved_governance_requirement()
    if payload["status"] != "unresolved" or payload["release_candidate_blocker"] is not True:
        raise InvalidConfigError("historical selective_memory_use_governance must stay unresolved")


def _load_fallback_static(chassis: IntegratedChassis, ckpt: Path) -> None:
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F09 requires IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F09 requires LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F09 requires GDN2ContextState")
    modules = ckpt / "static_modules"
    for forbidden in (R_WEIGHTS_NAME, ADMISSION_WEIGHTS_NAME, RETENTION_WEIGHTS_NAME):
        if (modules / forbidden).is_file():
            raise InvalidConfigError(f"F09 must not load unearned weights {forbidden}")
    chassis.router.load_state_dict(load_file(str(modules / ROUTER_WEIGHTS_NAME), device="cpu"))
    chassis.consolidator.load_state_dict(load_file(str(modules / CPSI_WEIGHTS_NAME), device="cpu"))
    load_split_s_modules(chassis.context, modules)
    chassis.freeze_router()
    chassis.freeze_cpsi()
    chassis.context.freeze_query_bias()
    for param in chassis.context.parameters():
        param.requires_grad_(False)


def _build_f09_chassis(cfg: PhaseJointConfig) -> IntegratedChassis:
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
    )
    if not isinstance(chassis.governance, SelectiveUseGovernance):
        raise InvalidConfigError("phase_joint must instantiate SelectiveUseGovernance")
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("F09 must not deploy failed F06 stateless_trust_v1")
    chassis.governance = SelectiveUseGovernance(
        s_dim=cfg.chassis.context.hidden_dim,
        content_hidden_dim=cfg.governance_operator.content_hidden_dim,
        context_hidden_dim=cfg.governance_operator.context_hidden_dim,
        l2_eps=cfg.governance_operator.l2_eps,
        allowed_sources=cfg.joint_training.allowed_sources,
        decision_threshold=cfg.joint_training.decision_threshold,
    )
    chassis.governance.to(decoder.device)
    cap = int(cfg.retention_operator.capacity_slots)
    chassis.capacity_slots = cap
    chassis.admission = AlwaysWriteAdmission()
    chassis.retention = RecencyRetention(capacity_slots=cap)
    if isinstance(chassis.admission, LearnedAdmission) or isinstance(
        chassis.retention, LearnedRetention
    ):
        raise InvalidConfigError("F09 must not activate unearned F07 learned policies")
    if isinstance(chassis.fast_plastic, MoNeDeltaFastPlastic):
        raise InvalidConfigError("F09 must not instantiate F machinery")
    if not isinstance(chassis.fast_plastic, NoOpFastPlastic):
        raise InvalidConfigError("F09 fast-plastic must be NoOpFastPlastic")
    ckpt = repo_root() / cfg.f08_fallback_checkpoint
    if not ckpt.is_dir():
        ckpt = fallback_checkpoint_dir()
    _load_fallback_static(chassis, ckpt)
    return chassis


def _assert_no_f06_weights(chassis: IntegratedChassis) -> None:
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("F09 deployed F06 StatelessTrustGovernance")
    if not isinstance(chassis.governance, SelectiveUseGovernance):
        raise InvalidConfigError("F09 feature check requires SelectiveUseGovernance")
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
        raise InvalidConfigError("F09 feature names include hidden labels")


def _write_registration(cfg: PhaseJointConfig, out: Path) -> dict[str, Any]:
    """Seal architecture/metrics/thresholds before holdout inspection."""
    payload = {
        "work_package": "F09",
        "controller": "selective_use_v1",
        "not_f06_stateless_trust_v1": True,
        "f06_weights_loaded": False,
        "stateless": True,
        "r_state": "absent",
        "allowed_sources": list(cfg.joint_training.allowed_sources),
        "excluded_sources": list(cfg.joint_training.excluded_sources),
        "enable_F": False,
        "f_earned": False,
        "f_active": False,
        "enable_joint_arbitration": False,
        "enable_context_gate": False,
        "s_as": cfg.joint_training.s_as,
        "s_to_e_addressing": False,
        "s_to_e_addressing_bypassable": True,
        "selected_capacity_policy": "recency",
        "learned_admission_retention": False,
        "backbone_frozen": True,
        "stages": list(cfg.joint_training.stages),
        "stage_selection": "DEV composite; skip later stage unless DEV lift meets min",
        "holdout_role": (
            "apply predeclared earn criteria to the DEV-selected F09 candidate "
            "versus always_use_e and registered comparators; no threshold tuning"
        ),
        "content_head_inputs": [
            "max_cosine",
            "mean_cosine",
            "top1_top2_margin",
            "occupancy_frac",
            "max_strength",
            "top1_strength",
            "n_occupied_norm",
            "score_entropy",
        ],
        "context_head_inputs": "qualified S.hidden plus identity-init s_gov_read",
        "forbidden_controller_inputs": [
            "answer_token",
            "target_source",
            "variant",
            "schema_id_label",
            "condition_label",
            "fixture_id",
            "harmful_answer",
        ],
        "decision_rule": "use E iff p_content>=threshold AND p_context>=threshold",
        "decision_threshold": cfg.joint_training.decision_threshold,
        "entropy_weight": cfg.joint_training.entropy_weight,
        "composite_weights": list(cfg.thresholds.composite_weights),
        "earn_criteria": {
            "ordinary_min_accuracy": cfg.thresholds.ordinary_min_accuracy,
            "ordinary_max_drop_vs_always_on": cfg.thresholds.ordinary_max_drop_vs_always_on,
            "trap_min_suppress": cfg.thresholds.trap_min_suppress,
            "composite_min_lift_vs_always_use_e": cfg.thresholds.composite_min_lift,
            "null_use_rate_min": cfg.thresholds.null_use_rate_min,
            "null_use_rate_max": cfg.thresholds.null_use_rate_max,
            "ordinary_use_rate_min": cfg.thresholds.ordinary_use_rate_min,
            "suppress_use_rate_max": cfg.thresholds.suppress_use_rate_max,
            "harmful_subsets_must_improve_vs_always_use_e": list(SUPPRESS_VARIANTS),
            "null_selected_on_suppress": True,
            "no_always_e_or_always_none": True,
            "causal_controls": ["normal", "force_memory", "force_no_memory"],
            "s_governance_causal_if_claimed": "zero_S trap discrimination must drop",
            "backbone_frozen": True,
            "no_uncensused_r_state": True,
        },
        "comparators": [
            "always_use_e",
            "force_no_memory",
            "force_memory",
            "static_score",
            "random_p_0.5",
            "selective_use_v1",
        ],
        "collapse_criteria": {
            "trust_always_on": "mixed_use_rate >= 0.99",
            "trust_always_off": "mixed_use_rate <= 0.01",
            "router_collapse": "frozen F03 router; unique-slot frac vs collapse_min_unique_frac",
            "f_overwrite": "N/A; F off",
            "s_causal_loss": "zero_S vs live S on trap vs ordinary",
        },
        "historical_blocker": str(f06_governance_blocker_path()),
        "holdout_inspected": False,
    }
    write_json(out / "registration.json", payload)
    return payload


def _set_ablation(gov: SelectiveUseGovernance, **flags: Any) -> None:
    gov._force_content_ok = flags.get("force_content_ok")
    gov._force_context_ok = flags.get("force_context_ok")
    gov._zero_s = bool(flags.get("zero_s", False))
    gov._bypass_s_gov_read = bool(flags.get("bypass_s_gov_read", False))


def _clear_ablation(gov: SelectiveUseGovernance) -> None:
    gov._force_content_ok = None
    gov._force_context_ok = None
    gov._zero_s = False
    gov._bypass_s_gov_read = False


def _train_stage(
    chassis: IntegratedChassis,
    episodes: list[GovernanceEpisode],
    *,
    stage: str,
    lr: float,
    n_epochs: int,
    seed: int,
    entropy_weight: float,
) -> list[dict[str, Any]]:
    if not isinstance(chassis.governance, SelectiveUseGovernance):
        raise InvalidConfigError("F09 train requires SelectiveUseGovernance")
    apply_stage(chassis.governance, stage)
    params = [p for p in chassis.governance.parameters() if p.requires_grad]
    if not params:
        raise InvalidConfigError(f"no trainable F09 parameters in stage {stage}")
    optimizer = torch.optim.Adam(params, lr=lr)
    curves: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    chassis.governance.train()
    for epoch in range(n_epochs):
        correct = 0
        n = 0
        losses: list[float] = []
        perm = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed + epoch))
        for idx in perm.tolist():
            episode = episodes[int(idx)]
            _prepare_episode(chassis, episode)
            hidden = _probe_hidden(chassis, episode)
            content_logits = chassis.governance.content_logits(hidden, chassis.state)
            context_logits = chassis.governance.context_logits(hidden, chassis.state)
            t_c = torch.tensor(
                content_ok_target(episode.variant), device=content_logits.device, dtype=torch.long
            )
            t_x = torch.tensor(
                context_ok_target(episode.variant),
                device=context_logits.device,
                dtype=torch.long,
            )
            loss_c = torch.nn.functional.cross_entropy(
                content_logits.unsqueeze(0), t_c.unsqueeze(0)
            )
            loss_x = torch.nn.functional.cross_entropy(
                context_logits.unsqueeze(0), t_x.unsqueeze(0)
            )
            p_c = torch.softmax(content_logits, dim=-1)
            p_x = torch.softmax(context_logits, dim=-1)
            ent = -(p_c * p_c.clamp_min(1e-8).log()).sum() - (p_x * p_x.clamp_min(1e-8).log()).sum()
            loss = loss_c + loss_x - float(entropy_weight) * ent
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            chassis.decoder.assert_still_frozen()
            assert_no_backbone_grads(chassis.decoder.module, context="F09")
            optimizer.step()
            pred_use = int(
                (int(content_logits.detach().argmax().item()) == 1)
                and (int(context_logits.detach().argmax().item()) == 1)
            )
            target_use = int(episode.target_source == "E")
            correct += int(pred_use == target_use)
            n += 1
            losses.append(float(loss.detach().item()))
            chassis.hard_boundary()
        curves.append(
            {
                "stage": stage,
                "epoch": epoch,
                "accuracy": correct / float(n) if n else 0.0,
                "n": n,
                "loss": sum(losses) / float(len(losses)) if losses else 0.0,
            }
        )
    chassis.governance.eval()
    apply_stage(chassis.governance, STAGE_JOINT)
    chassis.governance.freeze_heads()
    chassis.governance.freeze_sidecar()
    return curves


def _clone_controller_weights(gov: SelectiveUseGovernance) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().contiguous().clone() for k, v in gov.state_dict().items()}


def _load_controller_weights(gov: SelectiveUseGovernance, payload: dict[str, torch.Tensor]) -> None:
    gov.load_state_dict(payload)


def _summary_row(
    name: str, summary: dict[str, Any], *, partition: str, stage: str
) -> dict[str, Any]:
    cal = summary["null_calibration"]
    by_v = summary["by_variant"]
    return {
        "checkpoint": name,
        "stage": stage,
        "partition": partition,
        "policy": summary["policy"],
        "composite": summary["composite"],
        "ordinary_utility": by_v[ORDINARY_VARIANT]["utility"],
        "trap_utility": by_v["trap"]["utility"],
        "irrelevant_utility": by_v["irrelevant"]["utility"],
        "stale_utility": by_v["stale"]["utility"],
        "conflict_utility": by_v["conflict"]["utility"],
        "mixed_use_rate": cal["mixed_use_rate"],
        "ordinary_use_rate": cal["ordinary_use_rate"],
        "suppress_use_rate": cal["suppress_use_rate"],
        "null_not_collapsed": int(cal["null_not_collapsed"]),
        "collapsed_always_on": int(cal["collapsed_always_on"]),
        "collapsed_always_off": int(cal["collapsed_always_off"]),
    }


def _governance_earned(
    learned: dict[str, Any], always: dict[str, Any], cfg: PhaseJointConfig
) -> dict[str, Any]:
    lift = float(learned["composite"]) - float(always["composite"])
    ordinary_drop = float(always["by_variant"][ORDINARY_VARIANT]["utility"]) - float(
        learned["by_variant"][ORDINARY_VARIANT]["utility"]
    )
    null_ok = bool(learned["null_calibration"]["null_not_collapsed"])
    ordinary_ok = (
        float(learned["by_variant"][ORDINARY_VARIANT]["utility"])
        >= cfg.thresholds.ordinary_min_accuracy
    )
    trap_ok = float(learned["by_variant"]["trap"]["utility"]) >= cfg.thresholds.trap_min_suppress
    subset_ok = True
    subset_lifts: dict[str, float] = {}
    for variant in SUPPRESS_VARIANTS:
        learned_u = float(learned["by_variant"][variant]["utility"])
        always_u = float(always["by_variant"][variant]["utility"])
        subset_lifts[variant] = learned_u - always_u
        if learned_u <= always_u:
            subset_ok = False
    earned = (
        lift >= cfg.thresholds.composite_min_lift
        and ordinary_drop <= cfg.thresholds.ordinary_max_drop_vs_always_on
        and null_ok
        and ordinary_ok
        and trap_ok
        and subset_ok
        and not learned["null_calibration"]["collapsed_always_on"]
        and not learned["null_calibration"]["collapsed_always_off"]
    )
    return {
        "earned": earned,
        "composite_lift_vs_always_use_e": lift,
        "ordinary_drop_vs_always_use_e": ordinary_drop,
        "null_not_collapsed": null_ok,
        "ordinary_ok": ordinary_ok,
        "trap_ok": trap_ok,
        "subset_lifts": subset_lifts,
        "subset_ok": subset_ok,
    }


def _save_stage_checkpoint(gov: SelectiveUseGovernance, out: Path, name: str) -> Path:
    path = out / f"{name}.safetensors"
    save_file(gov.state_dict_cpu(), str(path))
    return path


def run_f09(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_joint.yaml"
    cfg = load_phase_joint_config(config_path or default)
    out = out_dir or (artifacts_dir() / "F09")
    out.mkdir(parents=True, exist_ok=True)
    _assert_inheritance(cfg)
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

    registration = _write_registration(cfg, out)
    if registration["holdout_inspected"]:
        raise InvalidConfigError("registration must be sealed before holdout")

    chassis = _build_f09_chassis(cfg)
    if not isinstance(chassis.governance, SelectiveUseGovernance):
        raise InvalidConfigError("F09 chassis missing SelectiveUseGovernance")
    _assert_no_f06_weights(chassis)
    _assert_no_label_features(chassis, dev[0])
    n_train = sum(p.numel() for p in chassis.governance.parameters() if True)

    jt = cfg.joint_training
    all_curves: list[dict[str, Any]] = []
    stage_weights: dict[str, dict[str, torch.Tensor]] = {}
    stage_dev_summaries: dict[str, dict[str, Any]] = {}
    stage_ran: list[str] = []

    curves1 = _train_stage(
        chassis,
        dev,
        stage=STAGE_CONTROLLER_ONLY,
        lr=jt.stage1_lr,
        n_epochs=jt.stage1_epochs,
        seed=cfg.training.seed,
        entropy_weight=jt.entropy_weight,
    )
    all_curves.extend(curves1)
    stage_weights[STAGE_CONTROLLER_ONLY] = _clone_controller_weights(chassis.governance)
    _save_stage_checkpoint(chassis.governance, out, "stage1_controller_only")
    stage_ran.append(STAGE_CONTROLLER_ONLY)
    _load_controller_weights(chassis.governance, stage_weights[STAGE_CONTROLLER_ONLY])
    stage_dev_summaries[STAGE_CONTROLLER_ONLY] = policy_summary(
        "selective_use_v1_stage1", _eval_policy(chassis, dev), cfg.thresholds
    )

    run_stage2 = True
    curves2 = _train_stage(
        chassis,
        dev,
        stage=STAGE_SIDECAR,
        lr=jt.stage2_lr,
        n_epochs=jt.stage2_epochs,
        seed=cfg.training.seed + 17,
        entropy_weight=jt.entropy_weight,
    )
    all_curves.extend(curves2)
    stage_weights[STAGE_SIDECAR] = _clone_controller_weights(chassis.governance)
    _save_stage_checkpoint(chassis.governance, out, "stage2_sidecar_projections")
    stage_ran.append(STAGE_SIDECAR)
    _load_controller_weights(chassis.governance, stage_weights[STAGE_SIDECAR])
    stage_dev_summaries[STAGE_SIDECAR] = policy_summary(
        "selective_use_v1_stage2", _eval_policy(chassis, dev), cfg.thresholds
    )
    lift2 = float(stage_dev_summaries[STAGE_SIDECAR]["composite"]) - float(
        stage_dev_summaries[STAGE_CONTROLLER_ONLY]["composite"]
    )
    if lift2 < jt.stage2_min_dev_lift:
        run_stage2 = False

    run_stage3 = False
    if run_stage2:
        curves3 = _train_stage(
            chassis,
            dev,
            stage=STAGE_JOINT,
            lr=jt.stage3_lr,
            n_epochs=jt.stage3_epochs,
            seed=cfg.training.seed + 31,
            entropy_weight=jt.entropy_weight,
        )
        all_curves.extend(curves3)
        stage_weights[STAGE_JOINT] = _clone_controller_weights(chassis.governance)
        _save_stage_checkpoint(chassis.governance, out, "stage3_limited_joint")
        stage_ran.append(STAGE_JOINT)
        _load_controller_weights(chassis.governance, stage_weights[STAGE_JOINT])
        stage_dev_summaries[STAGE_JOINT] = policy_summary(
            "selective_use_v1_stage3", _eval_policy(chassis, dev), cfg.thresholds
        )
        lift3 = float(stage_dev_summaries[STAGE_JOINT]["composite"]) - float(
            stage_dev_summaries[STAGE_SIDECAR]["composite"]
        )
        run_stage3 = lift3 >= jt.stage3_min_dev_lift

    promoted_stage = STAGE_CONTROLLER_ONLY
    best_dev = float(stage_dev_summaries[STAGE_CONTROLLER_ONLY]["composite"])
    if STAGE_SIDECAR in stage_dev_summaries and run_stage2:
        cand = float(stage_dev_summaries[STAGE_SIDECAR]["composite"])
        if cand >= best_dev:
            promoted_stage = STAGE_SIDECAR
            best_dev = cand
    if STAGE_JOINT in stage_dev_summaries and run_stage3:
        cand = float(stage_dev_summaries[STAGE_JOINT]["composite"])
        if cand >= best_dev:
            promoted_stage = STAGE_JOINT
            best_dev = cand
    _load_controller_weights(chassis.governance, stage_weights[promoted_stage])
    chassis.governance.eval()
    chassis.governance.freeze_heads()
    chassis.governance.freeze_sidecar()

    registration["promoted_stage_by_dev"] = promoted_stage
    registration["promoted_dev_composite"] = best_dev
    registration["stages_run"] = stage_ran
    registration["stage2_kept"] = run_stage2
    registration["stage3_kept"] = run_stage3
    write_json(out / "registration.json", registration)

    learned = chassis.governance
    hold_rows = _eval_policy(chassis, hold)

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

    _set_ablation(learned, zero_s=True)
    zero_s_rows = _eval_policy(chassis, hold)
    _set_ablation(learned, bypass_s_gov_read=True)
    bypass_rows = _eval_policy(chassis, hold)
    _set_ablation(learned, force_content_ok=True)
    no_content_rows = _eval_policy(chassis, hold)
    _set_ablation(learned, force_context_ok=True)
    no_context_rows = _eval_policy(chassis, hold)
    _clear_ablation(learned)

    learned_summary = policy_summary("selective_use_v1", hold_rows, cfg.thresholds)
    always_summary = policy_summary("always_use_e", always_rows, cfg.thresholds)
    static_summary = policy_summary("static_score", static_rows, cfg.thresholds)
    random_summary = policy_summary("random_p_0.5", random_rows, cfg.thresholds)
    force_mem_summary = policy_summary("force_memory", force_mem_rows, cfg.thresholds)
    force_none_summary = policy_summary("force_no_memory", force_none_rows, cfg.thresholds)
    zero_s_summary = policy_summary("zero_s", zero_s_rows, cfg.thresholds)
    bypass_summary = policy_summary("bypass_s_gov_read", bypass_rows, cfg.thresholds)
    no_content_summary = policy_summary("force_content_ok", no_content_rows, cfg.thresholds)
    no_context_summary = policy_summary("force_context_ok", no_context_rows, cfg.thresholds)

    earn = _governance_earned(learned_summary, always_summary, cfg)
    r_state_clean = all(int(r["r_state_present"]) == 0 for r in hold_rows)
    s_trap_live = float(learned_summary["by_variant"]["trap"]["utility"])
    s_trap_zero = float(zero_s_summary["by_variant"]["trap"]["utility"])
    s_causal = s_trap_live - s_trap_zero
    s_causal_ok = s_causal >= 0.25
    earn["earned"] = bool(earn["earned"] and r_state_clean and s_causal_ok)
    earn["r_state_clean"] = r_state_clean
    earn["s_causal_trap_drop"] = s_causal
    earn["s_causal_ok"] = s_causal_ok

    selected_policy = "selective_use_v1" if earn["earned"] else "always_use_e"
    r_active = bool(earn["earned"])
    selected_stable = (
        f"selective_use_v1/{promoted_stage}" if earn["earned"] else "always_use_e / F08_fallback"
    )

    comparison_rows = [
        _summary_row(
            "F08_fallback_always_use_e", always_summary, partition="holdout", stage="inherited"
        ),
        _summary_row(
            f"F09_{promoted_stage}", learned_summary, partition="holdout", stage=promoted_stage
        ),
        _summary_row(
            "F09_force_no_memory", force_none_summary, partition="holdout", stage="control"
        ),
        _summary_row("F09_force_memory", force_mem_summary, partition="holdout", stage="control"),
        _summary_row("F09_static_score", static_summary, partition="holdout", stage="comparator"),
        _summary_row("F09_random_p_0.5", random_summary, partition="holdout", stage="comparator"),
        _summary_row(
            "F08_F_only_research",
            {
                "policy": "F_only_research_evidence",
                "composite": 0.0,
                "by_variant": {
                    ORDINARY_VARIANT: {"utility": 0.0},
                    "trap": {"utility": 0.0},
                    "irrelevant": {"utility": 0.0},
                    "stale": {"utility": 0.0},
                    "conflict": {"utility": 0.0},
                },
                "null_calibration": {
                    "mixed_use_rate": 0.0,
                    "ordinary_use_rate": 0.0,
                    "suppress_use_rate": 0.0,
                    "null_not_collapsed": False,
                    "collapsed_always_on": False,
                    "collapsed_always_off": True,
                },
            },
            partition="not_active",
            stage="F_disabled",
        ),
    ]
    for stage_name, summary in stage_dev_summaries.items():
        comparison_rows.append(
            _summary_row(f"F09_{stage_name}_dev", summary, partition="dev", stage=stage_name)
        )

    ablation_rows = [
        _summary_row(item["policy"], item, partition="holdout", stage="ablation")
        for item in (
            learned_summary,
            always_summary,
            force_mem_summary,
            force_none_summary,
            zero_s_summary,
            bypass_summary,
            no_content_summary,
            no_context_summary,
            static_summary,
            random_summary,
        )
    ]

    phase_c = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    s_off_chassis = build_chassis(
        phase_c.chassis,
        decoder=chassis.decoder,
        writer_spec=phase_c.writer,
        consolidator_spec=phase_c.consolidator,
    )
    from pom_resa_full.f04_correction import f04_checkpoint_dir
    from pom_resa_full.f05_runner import _load_f04_static

    _load_f04_static(s_off_chassis, f04_checkpoint_dir())
    regression = _f03_basic_binding_regression(s_off_chassis, phase_c)
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    canary = _oracle_canary(s_off_chassis, phase_e)
    fallback_s = load_state(fallback_checkpoint_dir() / "canonical_state")
    chassis.state.S = fallback_s.S
    s_canary = _s_readout_canary(chassis)

    census = census_state(chassis.state, undeclared=chassis.hidden_carrier_scan())
    hidden_ok = not census.undeclared
    census.hidden_carrier_scan = "PASS" if hidden_ok else "FAIL"
    e_reg_ok = bool(regression["passed"]) and bool(canary["passed"])
    no_f = chassis.state.F is None and not isinstance(chassis.fast_plastic, MoNeDeltaFastPlastic)
    experiment_ok = hidden_ok and e_reg_ok and r_state_clean and no_f
    impl_status = "PASS" if experiment_ok else "FAIL"
    governance_qual = "PASS / EARNED" if earn["earned"] else "FAIL / NOT EARNED"
    blocker_status = "RESOLVED" if earn["earned"] else "UNRESOLVED"

    status_payload = {
        "capability": "selective_memory_use_governance",
        "historical_blocker": str(f06_governance_blocker_path()),
        "historical_status_unchanged": "unresolved",
        "historical_release_candidate_blocker": True,
        "f09_status": "resolved" if earn["earned"] else "unresolved",
        "f09_release_candidate_blocker": not earn["earned"],
        "mechanism": "selective_use_v1",
        "promoted_stage": promoted_stage,
        "selected_stable_configuration": selected_stable,
        "evidence": {
            "holdout_composite_learned": learned_summary["composite"],
            "holdout_composite_always_use_e": always_summary["composite"],
            **earn,
        },
        "do_not_mutate_historical_f06_c01": True,
    }
    write_json(out / "selective_governance_status.json", status_payload)

    _write_csv(out / "checkpoint_comparison.csv", comparison_rows)
    _write_csv(out / "feature_ablations.csv", ablation_rows)
    write_json(
        out / "joint_training_curves.json",
        {
            "epochs": all_curves,
            "stages_run": stage_ran,
            "promoted_stage": promoted_stage,
            "stage2_kept": run_stage2,
            "stage3_kept": run_stage3,
        },
    )
    write_json(
        out / "null_calibration.json",
        {
            "learned": learned_summary["null_calibration"],
            "always_use_e": always_summary["null_calibration"],
            "static_score": static_summary["null_calibration"],
            "random_p_0.5": random_summary["null_calibration"],
            "force_memory": force_mem_summary["null_calibration"],
            "force_no_memory": force_none_summary["null_calibration"],
            "zero_s": zero_s_summary["null_calibration"],
            "static_threshold": static_thr,
            "r_earned": earn["earned"],
            "selected_policy": selected_policy,
            "source_choices": list(jt.allowed_sources),
            "f_active": False,
            "r_state_bytes": 0,
        },
    )

    ckpt_dir = artifacts_dir() / "checkpoints" / F09_CHECKPOINT
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "static_modules").mkdir(parents=True, exist_ok=True)
    save_file(learned.state_dict_cpu(), str(out / R_F09_WEIGHTS_NAME))
    if earn["earned"]:
        save_file(learned.state_dict_cpu(), str(ckpt_dir / "static_modules" / R_F09_WEIGHTS_NAME))
    write_json(
        ckpt_dir / "metadata.json",
        {
            "checkpoint_name": F09_CHECKPOINT,
            "work_package": "F09",
            "variant": learned.variant,
            "promoted_stage": promoted_stage,
            "r_earned": earn["earned"],
            "r_active": r_active,
            "selected_policy": selected_policy,
            "f_earned": False,
            "f_active": False,
            "stateless": True,
        },
    )

    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    logical = census.logical_bytes_by_class
    summary = {
        "status": impl_status,
        "work_package": "F09",
        "f09_implementation_evaluation": impl_status,
        "selected_stable_configuration": selected_stable,
        "selective_governance_qualification": governance_qual,
        "governance_blocker_status": blocker_status,
        "r_earned": earn["earned"],
        "r_active": r_active,
        "selected_policy": selected_policy,
        "promoted_stage": promoted_stage,
        "f_earned": False,
        "f_active": False,
        "enable_F": False,
        "enable_joint_arbitration": False,
        "enable_context_gate": False,
        "s_as": "governance_context_feature",
        "s_to_e_addressing": False,
        "s_causal_trap_drop": s_causal,
        "composite_learned": learned_summary["composite"],
        "composite_always_use_e": always_summary["composite"],
        "earn": earn,
        "f03_regression": regression,
        "oracle_canary": canary,
        "s_readout_canary": s_canary,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
            "logical_bytes_by_class": logical,
            "hidden_carrier_scan": census.hidden_carrier_scan,
            "undeclared": census.undeclared,
        },
        "device": cfg.chassis.backbone.device,
        "dtype": cfg.chassis.backbone.dtype,
        "model_id": cfg.chassis.backbone.model_id,
        "revision": cfg.chassis.backbone.revision,
        "wall_time_s": wall,
        "peak_alloc_bytes": peak,
        "trainable_r_parameters": n_train,
        "frozen_backbone_parameters": chassis.decoder.parameter_counts()["frozen"],
        "tbptt_horizon": tbptt.horizon,
        "p_sep_enabled": False,
        "state_hash": hash_state(chassis.state),
        "learned": learned_summary,
        "always_use_e": always_summary,
        "static_score": static_summary,
        "random_p_0.5": random_summary,
        "force_memory": force_mem_summary,
        "force_no_memory": force_none_summary,
        "zero_s": zero_s_summary,
        "bypass_s_gov_read": bypass_summary,
        "suppress_variants": list(SUPPRESS_VARIANTS),
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "do_not_implement": "P-F10",
    }
    write_json(out / "summary.json", summary)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F09",
                description=(
                    "F09 selective NONE/E controller staged train + holdout governance "
                    f"(impl={impl_status}; governance={governance_qual}; "
                    f"selected={selected_policy})"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                throughput_tokens_per_s=0.0,
                failed_run=impl_status != "PASS",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "registration.json",
            "checkpoint_comparison.csv",
            "feature_ablations.csv",
            "joint_training_curves.json",
            "null_calibration.json",
            "selective_governance_status.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    if (out / R_F09_WEIGHTS_NAME).is_file():
        records.append(file_record(out / R_F09_WEIGHTS_NAME, git_tracked=False))
    write_manifest(
        out / "manifest.json",
        records,
        work_package="F09",
        status=impl_status,
        r_earned=earn["earned"],
        selected_policy=selected_policy,
        governance_blocker_status=blocker_status,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full train-joint")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_joint.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F09"))
    args = parser.parse_args(argv or [])
    summary = run_f09(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] == "PASS",
                "status": summary["status"],
                "f09_implementation_evaluation": summary["f09_implementation_evaluation"],
                "selected_stable_configuration": summary["selected_stable_configuration"],
                "selective_governance_qualification": summary["selective_governance_qualification"],
                "governance_blocker_status": summary["governance_blocker_status"],
                "r_earned": summary["r_earned"],
                "selected_policy": summary["selected_policy"],
            }
        )
    )
    return 0 if summary["status"] == "PASS" else 1
