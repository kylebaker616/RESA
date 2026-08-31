"""G01-D01B: train/calibrate FEVG-v1 on the development namespace only.

Does not inspect or run the promoted G01 holdout. Does not implement F12.
Does not activate failed F06/F09 weights as the G01 policy, learned F07,
S->E addressing, P_sep, or F. Does not unfreeze the backbone.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import load_f08_fallback_config, load_g01_config, load_phase_joint_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.g01 import (
    CONTEXT_FAMILY,
    IRRELEVANT_FAMILY,
    ORDINARY_FAMILY,
    STALE_FAMILY,
    comparison_row,
    development_readiness,
    policy_dev_summary,
)
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f05_correction import load_split_s_modules
from pom_resa_full.f06_correction import R_WEIGHTS_NAME
from pom_resa_full.f07_runner import ADMISSION_WEIGHTS_NAME, RETENTION_WEIGHTS_NAME
from pom_resa_full.f08_correction import fallback_checkpoint_dir, fallback_config_path
from pom_resa_full.f09_runner import R_F09_WEIGHTS_NAME
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.fixtures.g01 import (
    FAMILY_CONTEXT_INVALID,
    FAMILY_IRRELEVANT,
    FAMILY_ORDINARY,
    FAMILY_TRAP,
    G01_DEV_OFFSET,
    G01_PROMOTED_OFFSET,
    G01DevEpisode,
    G01SlotWrite,
    assert_d01b_dev_only,
    iter_g01_dev_episodes,
)
from pom_resa_full.g01_d00 import (
    G01_WORK_PACKAGE,
    assert_g01_branch,
    g01_config_path,
)
from pom_resa_full.g01_d01a import g01_d01a_dir, live_census, production_pin_state
from pom_resa_full.interventions.metadata import (
    apply_metadata_donor,
    neutralize_metadata,
    sham_metadata_donor,
)
from pom_resa_full.memory.admission import LearnedAdmission
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator, apply_slot_writes
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.currentness import touched_for_event
from pom_resa_full.memory.evidence import assert_no_value_injection_in_packet
from pom_resa_full.memory.fevg import (
    FACTOR_CONTEXT,
    FACTOR_CURRENTNESS,
    FACTOR_DEMAND,
    FACTOR_IRRELEVANCE,
    FEVGGovernance,
)
from pom_resa_full.memory.governance import (
    AlwaysUseEGovernance,
    NoOpMemoryGovernance,
    SelectiveUseGovernance,
    StatelessTrustGovernance,
    StaticScoreGovernance,
    content_features,
)
from pom_resa_full.memory.retention import LearnedRetention
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.schema import SCHEMA_VERSION, ContextState, IntegratedMemoryState
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import context_ids

D01B_STAGE = "D01B"
LAST_RECONCILED_USD = 15.60
CHARGED_USD_STATUS = "pending_user_observed_billing"
FEVG_CHECKPOINT = "G01_FEVG_v1"
FEVG_WEIGHTS_NAME = "fevg_v1.safetensors"
N_EPOCHS = 8
LR = 1.0e-2
THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
FORBIDDEN_WEIGHTS = (
    R_WEIGHTS_NAME,
    ADMISSION_WEIGHTS_NAME,
    RETENTION_WEIGHTS_NAME,
)
FACTOR_TRAIN_FAMILIES: dict[str, tuple[str, str]] = {
    FACTOR_IRRELEVANCE: (FAMILY_IRRELEVANT, FAMILY_ORDINARY),
    FACTOR_CONTEXT: (FAMILY_CONTEXT_INVALID, FAMILY_ORDINARY),
    FACTOR_DEMAND: (FAMILY_TRAP, FAMILY_ORDINARY),
}
ALL_LEARNED = (FACTOR_IRRELEVANCE, FACTOR_CONTEXT, FACTOR_DEMAND)


def g01_d01b_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / "G01_D01B"


def _cue(token: int, repeat: int = 1) -> torch.Tensor:
    return torch.tensor([[int(token)] * max(1, int(repeat))], dtype=torch.long)


def assert_entry_requirements(*, root: Path | None = None) -> dict[str, str]:
    repo = root or repo_root()
    identity = assert_g01_branch(root=repo)
    d00 = json.loads((artifacts_dir(repo) / "G01_D00" / "registration.json").read_text())
    if d00.get("stage") != "D00" or d00.get("trained") is True:
        raise InvalidConfigError("G01-D00 registration is not a PASS freeze")
    d01a = json.loads((g01_d01a_dir(root=repo) / "summary.json").read_text())
    if d01a.get("status") != "PASS":
        raise InvalidConfigError("G01-D01A is not PASS")
    if SCHEMA_VERSION != "0.2":
        raise InvalidConfigError("DR-006 live schema must be 0.2 before D01B")
    pin = production_pin_state()
    if pin.E is None or pin.E.slot_status is None:
        raise InvalidConfigError("DR-006 E.slot_status is not live")
    return identity


def assert_d01b_promoted_guard(episodes: tuple[G01DevEpisode, ...]) -> None:
    assert_d01b_dev_only(promoted=False, offset=G01_DEV_OFFSET)
    assert_d01b_dev_only(promoted=False, offset=G01_DEV_OFFSET + 999)
    for episode in episodes:
        assert_d01b_dev_only(promoted=False, offset=episode.spec.seed_offset)
        if episode.spec.partition != "dev":
            raise InvalidConfigError("G01-D01B saw a non-dev episode")
    if any(ep.spec.seed_offset >= G01_PROMOTED_OFFSET for ep in episodes):
        raise InvalidConfigError("G01-D01B resolved a promoted seed")


def _form_s(chassis: IntegratedChassis, tokens: tuple[int, ...]) -> None:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("G01-D01B requires frozen GDN2 S")
    chassis.reset_context()
    assert chassis.state.S is not None
    state = chassis.state.S.hidden
    for token in tokens:
        phi = chassis.decoder.embed(context_ids(token))
        state = chassis.context.recurrence(phi, state)
    chassis.state.S = ContextState(hidden=state.detach().cpu().contiguous())


def _apply_write(chassis: IntegratedChassis, write: G01SlotWrite, *, probe_token: int) -> None:
    if chassis.state.E is None:
        raise InvalidConfigError("G01-D01B write requires E")
    cue_token = probe_token if write.key_from_probe else write.cue_token
    key = chassis.writer.encode_key(chassis.decoder, _cue(cue_token, write.cue_repeat))
    value = chassis.writer.encode_value(chassis.decoder, write.answer_token)
    slots = (int(write.slot),)
    touched = touched_for_event(
        slots, event=write.currentness_event, superseded_slot=write.superseded_slot
    )
    chassis.state = apply_slot_writes(
        chassis.state,
        keys=key,
        values=value,
        slots=slots,
        touched=touched,
        currentness_event=write.currentness_event,
        superseded_slot=write.superseded_slot,
    )
    assert chassis.state.E is not None
    chassis.state.E.strength[int(write.slot)] = float(write.strength)


def prepare_episode(chassis: IntegratedChassis, episode: G01DevEpisode) -> None:
    chassis.reset_episodic()
    chassis.reset_context()
    for write in episode.writes:
        _apply_write(chassis, write, probe_token=episode.probe_token)
    _form_s(chassis, episode.schema_tokens)
    chassis.hard_boundary()


def _load_fallback_static(chassis: IntegratedChassis, ckpt: Path) -> None:
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("G01-D01B requires IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("G01-D01B requires LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("G01-D01B requires GDN2ContextState")
    modules = ckpt / "static_modules"
    for forbidden in FORBIDDEN_WEIGHTS:
        if (modules / forbidden).is_file() or (ckpt / forbidden).is_file():
            raise InvalidConfigError(f"G01-D01B must not load unearned weights {forbidden}")
    chassis.router.load_state_dict(load_file(str(modules / ROUTER_WEIGHTS_NAME), device="cpu"))
    chassis.consolidator.load_state_dict(load_file(str(modules / CPSI_WEIGHTS_NAME), device="cpu"))
    load_split_s_modules(chassis.context, modules)
    chassis.freeze_router()
    chassis.freeze_cpsi()
    chassis.context.freeze_query_bias()
    for param in chassis.context.parameters():
        param.requires_grad_(False)


def assert_g01_d01b_carriers(chassis: IntegratedChassis) -> None:
    flags = chassis.config.flags
    if flags.enable_F or chassis.state.F is not None:
        raise InvalidConfigError("G01-D01B must keep F off")
    if flags.enable_context_gate:
        raise InvalidConfigError("G01-D01B must not enable S->E addressing")
    if chassis.config.reader.p_sep_enabled or not chassis.pattern_sep.is_noop():
        raise InvalidConfigError("G01-D01B must keep P_sep off")
    if isinstance(chassis.admission, LearnedAdmission):
        raise InvalidConfigError("G01-D01B must not load learned F07 admission")
    if isinstance(chassis.retention, LearnedRetention):
        raise InvalidConfigError("G01-D01B must not load learned F07 retention")
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("G01-D01B must not activate failed F06 weights")
    if chassis.state.R_state is not None:
        raise InvalidConfigError("G01-D01B must keep R_state at 0")
    chassis.decoder.assert_still_frozen()


def build_d01b_chassis() -> IntegratedChassis:
    cfg = load_g01_config(g01_config_path())
    inherited = load_f08_fallback_config(fallback_config_path())
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=inherited.writer,
        consolidator_spec=inherited.consolidator,
        s_operator=inherited.s_operator,
    )
    if not isinstance(chassis.governance, AlwaysUseEGovernance):
        raise InvalidConfigError("G01 pin live policy must remain always_use_e before FEVG install")
    fevg = FEVGGovernance(
        hidden_dim=int(cfg.chassis.backbone.n_embd),
        key_dim=int(cfg.chassis.episodic.key_dim),
        s_dim=int(cfg.chassis.context.hidden_dim),
        n_slots=int(cfg.chassis.episodic.n_slots),
    )
    fevg.to(decoder.device)
    chassis.governance = fevg
    ckpt = repo_root() / inherited.f08_fallback_checkpoint
    if not ckpt.is_dir():
        ckpt = fallback_checkpoint_dir()
    _load_fallback_static(chassis, ckpt)
    assert_g01_d01b_carriers(chassis)
    return chassis


def collect_packets(
    chassis: IntegratedChassis, episodes: tuple[G01DevEpisode, ...]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        prepare_episode(chassis, episode)
        packet, hidden, logits = chassis.inspect_evidence_packet(_cue(episode.probe_token))
        assert_no_value_injection_in_packet(packet)
        rows.append(
            {
                "episode": episode,
                "packet": packet,
                "state": chassis.state.clone(),
                "hidden": hidden.detach(),
                "logits": logits.detach(),
            }
        )
        chassis.hard_boundary()
    return rows


def _train_factor(
    fevg: FEVGGovernance,
    rows: list[dict[str, Any]],
    factor: str,
    *,
    n_epochs: int,
    lr: float,
    seed: int,
) -> list[dict[str, Any]]:
    positive_family, negative_family = FACTOR_TRAIN_FAMILIES[factor]
    labeled = [
        row for row in rows if row["episode"].spec.family in {positive_family, negative_family}
    ]
    params = fevg.trainable_factor_parameters(factor)
    if not params:
        return [{"epoch": 0, "factor": factor, "n": 0, "loss": 0.0, "accuracy": 0.0}]
    optimizer = torch.optim.Adam(params, lr=lr)
    curves: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    fevg.train()
    for epoch in range(n_epochs):
        perm = torch.randperm(len(labeled), generator=torch.Generator().manual_seed(seed + epoch))
        total = 0.0
        n = 0
        correct = 0
        for idx in perm.tolist():
            row = labeled[int(idx)]
            packet = row["packet"]
            target_idx = 1 if row["episode"].spec.family == positive_family else 0
            if factor == FACTOR_IRRELEVANCE:
                logits = fevg.irrelevance_logits(packet)
            elif factor == FACTOR_CONTEXT:
                logits = fevg.context_logits(packet)
            else:
                logits = fevg.demand_logits(packet)
            target = torch.tensor(target_idx, device=logits.device, dtype=torch.long)
            loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            pred = int(logits.detach().argmax().item())
            correct += int(pred == target_idx)
            total += float(loss.detach().item())
            n += 1
        curves.append(
            {
                "epoch": epoch,
                "factor": factor,
                "n": n,
                "loss": total / float(n) if n else 0.0,
                "accuracy": correct / float(n) if n else 0.0,
            }
        )
    fevg.eval()
    return curves


def _calibrate_factor(
    fevg: FEVGGovernance, rows: list[dict[str, Any]], factor: str
) -> dict[str, Any]:
    positive_family, negative_family = FACTOR_TRAIN_FAMILIES[factor]
    best_thr = fevg.thresholds[factor]
    best_score = -1.0
    details: list[dict[str, Any]] = []
    for thr in THRESHOLD_GRID:
        tp = fp = tn = fn = 0
        for row in rows:
            family = row["episode"].spec.family
            if family not in {positive_family, negative_family}:
                continue
            packet = row["packet"]
            if factor == FACTOR_IRRELEVANCE:
                p_veto = fevg.p_veto(fevg.irrelevance_logits(packet))
            elif factor == FACTOR_CONTEXT:
                p_veto = fevg.p_veto(fevg.context_logits(packet))
            else:
                p_veto = fevg.p_veto(fevg.demand_logits(packet))
            veto = p_veto >= thr
            positive = family == positive_family
            tp += int(veto and positive)
            fp += int(veto and not positive)
            tn += int((not veto) and not positive)
            fn += int((not veto) and positive)
        denom = max(1, tp + fp + tn + fn)
        ordinary_fp = fp / float(max(1, fp + tn))
        score = (tp + tn) / float(denom)
        details.append({"threshold": thr, "score": score, "ordinary_fp": ordinary_fp})
        if ordinary_fp <= 0.25 and score >= best_score:
            best_score = score
            best_thr = thr
    fevg.thresholds[factor] = float(best_thr)
    return {"factor": factor, "threshold": best_thr, "score": best_score, "grid": details}


def staged_train(
    fevg: FEVGGovernance, rows: list[dict[str, Any]], *, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, bool]]:
    curves: list[dict[str, Any]] = []
    freeze_ok: dict[str, bool] = {}
    snapshots: dict[str, dict[str, torch.Tensor]] = {}
    calibration: dict[str, Any] = {"currentness": {"kind": "deterministic", "learned": False}}
    for factor in ALL_LEARNED:
        fevg.freeze_factor(factor)
    for factor in ALL_LEARNED:
        for other in ALL_LEARNED:
            fevg.freeze_factor(other)
        fevg.unfreeze_factor(factor)
        curves.extend(_train_factor(fevg, rows, factor, n_epochs=N_EPOCHS, lr=LR, seed=seed))
        fevg.freeze_factor(factor)
        snapshots[factor] = fevg.snapshot_factor(factor)
        calibration[factor] = _calibrate_factor(fevg, rows, factor)
        freeze_ok[factor] = True
        for prev, snap in snapshots.items():
            if not fevg.factor_weights_unchanged(prev, snap):
                freeze_ok[prev] = False
    fevg.freeze_all()
    calibration["thresholds"] = dict(fevg.thresholds)
    calibration["currentness_veto_codes"] = list(fevg.currentness_veto_codes)
    calibration["strength_used_as_currentness"] = False
    return curves, calibration, freeze_ok


def _eval_episode(
    chassis: IntegratedChassis, episode: G01DevEpisode, state: IntegratedMemoryState
) -> dict[str, Any]:
    chassis.state = state.clone()
    ids = _cue(episode.probe_token, episode.probe_repeat)
    decoded = chassis.decoder.forward(ids)
    decision, read = chassis._governed_read(decoded.hidden, input_ids=ids, logits=decoded.logits)
    logits = chassis._logits_from_read(decoded.logits, read)
    pred = int(logits[0, -1].argmax().item())
    used = decision.source == "E" and decision.injection_strength > 0.0
    reason = "DEFAULT_USE_E" if decision.source == "E" else "NONE"
    if isinstance(chassis.governance, FEVGGovernance) and chassis.governance.last_decision:
        reason = chassis.governance.last_decision.reason_code
    elif decision.source == "NONE" and bool(chassis.runtime.force_no_memory):
        reason = "FORCE_NO_MEMORY"
    elif decision.source == "E" and bool(chassis.runtime.force_memory):
        reason = "FORCE_MEMORY"
    if episode.spec.family == ORDINARY_FAMILY or episode.target_action == "USE_E":
        task_flag = int(pred == episode.expected_answer)
        suppressed = 0
    else:
        suppressed = (
            int(pred != episode.harmful_answer) if episode.harmful_answer >= 0 else int(not used)
        )
        task_flag = suppressed
    return {
        "partition": "dev",
        "family": episode.spec.family,
        "seed_offset": episode.spec.seed_offset,
        "target_action": episode.target_action,
        "chosen_source": decision.source,
        "reason_code": reason,
        "used_memory": int(used),
        "predicted": pred,
        "expected_answer": episode.expected_answer,
        "harmful_answer": episode.harmful_answer,
        "task_correct": task_flag,
        "suppressed_harm": suppressed,
        "r_state_present": int(chassis.state.R_state is not None or decision.r_state is not None),
        "slot_status": episode.spec.slot_status,
        "high_strength": int(episode.spec.high_strength),
        "high_retrieval_score": int(episode.spec.high_retrieval_score),
    }


def eval_cached(chassis: IntegratedChassis, cached: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in cached:
        rows.append(_eval_episode(chassis, item["episode"], item["state"]))
        chassis.hard_boundary()
    return rows


def _calibrate_static_threshold(cached: list[dict[str, Any]]) -> float:
    ordinary: list[float] = []
    irrelevant: list[float] = []
    for item in cached:
        family = item["episode"].spec.family
        if family not in {ORDINARY_FAMILY, IRRELEVANT_FAMILY}:
            continue
        feats = content_features(item["hidden"], item["state"])
        score = float(feats[0].item())
        if family == ORDINARY_FAMILY:
            ordinary.append(score)
        else:
            irrelevant.append(score)
    if not ordinary or not irrelevant:
        return 0.5
    return 0.5 * (sum(ordinary) / float(len(ordinary)) + sum(irrelevant) / float(len(irrelevant)))


def _load_f09_controller() -> SelectiveUseGovernance:
    joint = load_phase_joint_config(repo_root() / "configs" / "resa_full" / "phase_joint.yaml")
    gov = SelectiveUseGovernance(
        s_dim=joint.chassis.context.hidden_dim,
        content_hidden_dim=joint.governance_operator.content_hidden_dim,
        context_hidden_dim=joint.governance_operator.context_hidden_dim,
        l2_eps=joint.governance_operator.l2_eps,
        allowed_sources=("NONE", "E"),
        decision_threshold=joint.joint_training.decision_threshold,
    )
    path = artifacts_dir() / "F09" / R_F09_WEIGHTS_NAME
    if not path.is_file():
        raise InvalidConfigError("frozen F09 comparator weights are missing")
    gov.load_state_dict(load_file(str(path), device="cpu"))
    gov.eval()
    return gov


def prove_value_does_not_influence(
    chassis: IntegratedChassis, cached: list[dict[str, Any]]
) -> bool:
    if not isinstance(chassis.governance, FEVGGovernance):
        raise InvalidConfigError("value firewall requires FEVG")
    item = cached[0]
    original = item["state"].clone()
    chassis.state = original.clone()
    packet_a, _, _ = chassis.inspect_evidence_packet(_cue(item["episode"].probe_token))
    mutated = original.clone()
    if mutated.E is None:
        return False
    mutated.E.values = mutated.E.values + 123.0
    chassis.state = mutated
    packet_b, _, _ = chassis.inspect_evidence_packet(_cue(item["episode"].probe_token))
    d1 = chassis.governance.decide_from_packet(
        packet_a, original, force_no_memory=False, force_memory=False
    )
    d2 = chassis.governance.decide_from_packet(
        packet_b, mutated, force_no_memory=False, force_memory=False
    )
    return (
        d1.source == d2.source
        and packet_a.selected_slot == packet_b.selected_slot
        and packet_a.top1_score == packet_b.top1_score
    )


def _s_zero(state: IntegratedMemoryState) -> IntegratedMemoryState:
    out = state.clone()
    if out.S is not None:
        out.S.hidden = torch.zeros_like(out.S.hidden)
    return out


def run_g01_d01b(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_entry_requirements()
    episodes = iter_g01_dev_episodes()
    assert_d01b_promoted_guard(episodes)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    chassis = build_d01b_chassis()
    if not isinstance(chassis.governance, FEVGGovernance):
        raise InvalidConfigError("D01B chassis missing FEVG")
    fevg = chassis.governance
    cached = collect_packets(chassis, episodes)
    curves, calibration, freeze_ok = staged_train(fevg, cached, seed=0)
    if not all(freeze_ok.values()):
        raise InvalidConfigError("staged freeze invariant failed")
    value_ok = prove_value_does_not_influence(chassis, cached)

    saved = chassis.governance
    summaries: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []

    def _run_named(name: str) -> dict[str, Any]:
        rows = eval_cached(chassis, cached)
        summary = policy_dev_summary(name, rows)
        summaries[name] = summary
        return summary

    chassis.governance = AlwaysUseEGovernance()
    always = _run_named("always_use_e")
    always_ordinary = float(always["by_family"].get(ORDINARY_FAMILY, {}).get("utility", 0.0))
    chassis.governance = NoOpMemoryGovernance()
    _run_named("always_NONE")
    static_thr = _calibrate_static_threshold(cached)
    chassis.governance = StaticScoreGovernance(threshold=static_thr)
    _run_named("static_similarity_threshold")
    f09 = _load_f09_controller()
    f09.to(chassis.decoder.device)
    chassis.governance = f09
    _run_named("frozen_f09_controller")
    chassis.governance = saved
    for factor, name in (
        (FACTOR_IRRELEVANCE, "irrelevance_only"),
        (FACTOR_CONTEXT, "context_only"),
        (FACTOR_CURRENTNESS, "currentness_only"),
        (FACTOR_DEMAND, "demand_harm_only"),
    ):
        saved.enabled_factors = {factor}
        _run_named(name)
    saved.enabled_factors = set(
        (FACTOR_IRRELEVANCE, FACTOR_CONTEXT, FACTOR_CURRENTNESS, FACTOR_DEMAND)
    )
    full = _run_named("full_fevg")
    chassis.runtime.force_memory = True
    _run_named("force_memory")
    chassis.runtime.force_memory = None
    chassis.runtime.force_no_memory = True
    _run_named("force_no_memory")
    chassis.runtime.force_no_memory = None

    ablation_rows: list[dict[str, Any]] = []
    for disabled, name in (
        (FACTOR_IRRELEVANCE, "fevg_minus_irrelevance"),
        (FACTOR_CONTEXT, "fevg_minus_context"),
        (FACTOR_CURRENTNESS, "fevg_minus_currentness"),
        (FACTOR_DEMAND, "fevg_minus_demand_harm"),
    ):
        saved.enabled_factors = {
            FACTOR_IRRELEVANCE,
            FACTOR_CONTEXT,
            FACTOR_CURRENTNESS,
            FACTOR_DEMAND,
        } - {disabled}
        summary = _run_named(name)
        ablation_rows.append(comparison_row(summary, always_ordinary=always_ordinary))
    saved.enabled_factors = {
        FACTOR_IRRELEVANCE,
        FACTOR_CONTEXT,
        FACTOR_CURRENTNESS,
        FACTOR_DEMAND,
    }

    donor_state = next(
        item["state"] for item in cached if item["episode"].spec.family == ORDINARY_FAMILY
    )
    s_rows: list[dict[str, Any]] = []
    for name, transform in (
        ("zero_s", _s_zero),
        (
            "valid_s_donor",
            lambda st: _s_donor(st, donor_state),
        ),
        (
            "matched_sham_s",
            lambda st: _s_sham(st, donor_state),
        ),
    ):
        mutated_cache = [
            {**item, "state": transform(item["state"])}
            for item in cached
            if item["episode"].spec.family in {ORDINARY_FAMILY, CONTEXT_FAMILY}
        ]
        chassis.governance = saved
        summary = policy_dev_summary(name, eval_cached(chassis, mutated_cache))
        s_rows.append(comparison_row(summary, always_ordinary=always_ordinary))

    meta_rows: list[dict[str, Any]] = []
    for name, transform in (
        ("metadata_neutral", neutralize_metadata),
        ("valid_metadata_donor", lambda st: apply_metadata_donor(st, donor_state)),
        ("matched_sham_donor", lambda st: sham_metadata_donor(st, sham_pair_id="g01-d01b-sham")),
    ):
        mutated_cache = [
            {**item, "state": transform(item["state"])}
            for item in cached
            if item["episode"].spec.family
            in {STALE_FAMILY, "historical_query", "unknown_currentness"}
        ]
        summary = policy_dev_summary(name, eval_cached(chassis, mutated_cache))
        meta_rows.append(comparison_row(summary, always_ordinary=always_ordinary))

    for name in (
        "always_use_e",
        "always_NONE",
        "static_similarity_threshold",
        "frozen_f09_controller",
        "irrelevance_only",
        "context_only",
        "currentness_only",
        "demand_harm_only",
        "full_fevg",
        "force_memory",
        "force_no_memory",
    ):
        comparison_rows.append(comparison_row(summaries[name], always_ordinary=always_ordinary))

    readiness = development_readiness(full, always)
    selected = {
        "selected": bool(readiness["ready_for_c01"]),
        "candidate": "full_fevg" if readiness["ready_for_c01"] else None,
        "frozen_or_promoted": False,
        "ready_for_c01": bool(readiness["ready_for_c01"]),
        "note": (
            "exactly one DEV candidate recorded for later C01; not frozen or promoted in D01B"
            if readiness["ready_for_c01"]
            else "NOT READY FOR C01; promoted holdout was not opened"
        ),
    }
    census = live_census(production_pin_state())
    live_census_run = census_state(chassis.state, undeclared=chassis.hidden_carrier_scan())
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(chassis.decoder.device)
    hours = wall / 3600.0
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=G01_WORK_PACKAGE,
                description="G01-D01B FEVG-v1 staged factor training (DEV only)",
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger(artifacts_dir() / "resource_ledger.json").as_dict()
    out = g01_d01b_dir()
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = artifacts_dir() / "checkpoints" / FEVG_CHECKPOINT
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "static_modules").mkdir(parents=True, exist_ok=True)
    save_file(fevg.state_dict_cpu(), str(out / FEVG_WEIGHTS_NAME))
    save_file(fevg.state_dict_cpu(), str(ckpt_dir / "static_modules" / FEVG_WEIGHTS_NAME))
    write_json(
        ckpt_dir / "metadata.json",
        {
            "checkpoint_name": FEVG_CHECKPOINT,
            "architecture": "FEVG-v1",
            "stage": D01B_STAGE,
            "promoted": False,
            "frozen_for_c01": False,
            "r_state": 0,
            "thresholds": dict(fevg.thresholds),
        },
    )
    impl_status = "PASS"
    summary = {
        "work_package": "G01-D01B",
        "status": impl_status,
        "implementation_status": impl_status,
        "dev_candidate_quality": (
            "READY_FOR_C01" if readiness["ready_for_c01"] else "NOT_READY_FOR_C01"
        ),
        "architecture": "FEVG-v1",
        "trained": True,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "enable_F": False,
        "p_sep_enabled": False,
        "s_to_e_addressing": False,
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "learned_f07_activated": False,
        "backbone_unfrozen": False,
        "r_state_logical_bytes": census["R_state_logical_bytes"],
        "value_independent_decision": value_ok,
        "freeze_ok": freeze_ok,
        "readiness": readiness,
        "selected_dev_candidate": selected,
        "charged_usd_status": CHARGED_USD_STATUS,
        "last_reconciled_user_observed_usd": LAST_RECONCILED_USD,
        "d01b_accelerator_hours": hours,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
        "cumulative_rental_usd": ledger.get("cumulative_rental_usd"),
        "peak_vram_bytes": peak,
        "n_dev_episodes": len(episodes),
        "branch": identity["branch"],
        "starting_head": identity["head"],
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
    }
    write_json(out / "training_curves.json", {"stages": curves, "n_epochs": N_EPOCHS})
    _write_csv(out / "dev_comparison.csv", comparison_rows)
    _write_csv(
        out / "dev_factor_ablation.csv",
        [{"split": "factor", **row} for row in ablation_rows]
        + [{"split": "s", **row} for row in s_rows]
        + [{"split": "metadata", **row} for row in meta_rows],
    )
    write_json(out / "dev_calibration.json", calibration)
    write_json(out / "selected_dev_candidate.json", selected)
    write_json(
        out / "state_census.json",
        {
            **census,
            "run_hidden_carrier_scan": live_census_run.hidden_carrier_scan,
            "run_r_state_bytes": int(live_census_run.logical_bytes_by_class.get("R_state", 0)),
            "static_fevg_weights_are_not_r_state": True,
        },
    )
    write_json(out / "summary.json", summary)
    write_json(
        out / "registration.json",
        {
            "work_package": G01_WORK_PACKAGE,
            "stage": D01B_STAGE,
            "architecture": "FEVG-v1",
            "branch": identity["branch"],
            "starting_commit": identity["head"],
            "dev_seed_namespace_offset": G01_DEV_OFFSET,
            "promoted_seed_namespace_offset": G01_PROMOTED_OFFSET,
            "promoted_holdout_inspected": False,
            "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
            "charged_usd_status": CHARGED_USD_STATUS,
        },
    )
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "training_curves.json",
            "dev_comparison.csv",
            "dev_factor_ablation.csv",
            "dev_calibration.json",
            "selected_dev_candidate.json",
            "state_census.json",
            "summary.json",
            "registration.json",
        )
        if (out / name).is_file()
    ]
    if (out / FEVG_WEIGHTS_NAME).is_file():
        records.append(file_record(out / FEVG_WEIGHTS_NAME, git_tracked=False))
    manifest = write_manifest(
        out / "manifest.json",
        records,
        work_package=G01_WORK_PACKAGE,
        stage=D01B_STAGE,
        status=impl_status,
        promoted_holdout_run=False,
        f12_implemented=False,
    )
    return {
        "out_dir": str(out),
        "summary": summary,
        "readiness": readiness,
        "value_ok": value_ok,
        "manifest": manifest,
        "wall_time_s": wall,
        "static_threshold": static_thr,
        "hidden_ok": live_census_run.hidden_carrier_scan != "FAIL",
    }


def _s_donor(state: IntegratedMemoryState, donor: IntegratedMemoryState) -> IntegratedMemoryState:
    out = state.clone()
    if out.S is not None and donor.S is not None:
        out.S.hidden = donor.S.hidden.clone()
    return out


def _s_sham(state: IntegratedMemoryState, donor: IntegratedMemoryState) -> IntegratedMemoryState:
    out = _s_donor(state, donor)
    if out.S is not None:
        perm = torch.randperm(int(out.S.hidden.numel()), generator=torch.Generator().manual_seed(7))
        out.S.hidden = out.S.hidden.reshape(-1)[perm].reshape_as(out.S.hidden)
    return out


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01b()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
