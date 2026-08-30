"""F10 evidence runner: Memory Lifecycle Benchmark stress and failure localization.

No training. Starts from reviewed F08_fallback_E_Cpsi_S_v1 + always_use_e + recency.
Does not load F09 selective_use_v1, F06 R, F07 learned admission/retention, or F.
"""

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
from pom_resa_full.config import (
    PhaseLifecycleConfig,
    load_phase_c_config,
    load_phase_e_config,
    load_phase_lifecycle_config,
    load_phase_retention_config,
    load_phase_s_config,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.governance import ORDINARY_VARIANT, SUPPRESS_VARIANTS, policy_summary
from pom_resa_full.eval.key_geometry import run_key_geometry
from pom_resa_full.eval.lifecycle import (
    F09_PRIOR_GOVERNANCE_EVIDENCE,
    INHERITED_THRESHOLDS,
    PROSPECTIVE_BEST_CONFIG,
    PROSPECTIVE_BEST_SIMPLE_CONFIG,
    interference_per_write,
    load_at_retention,
    localize_from_results,
    mean,
)
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.eval.retention import SIMPLE_POLICIES, summarize_policy_rows
from pom_resa_full.eval.s_qualification import classify_squal
from pom_resa_full.f01_runner import run_worker
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import (
    _full_context_ceiling,
    _oracle_canary,
    _peak_alloc_bytes,
    _probe_episode,
    _run_episode_writes,
)
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME
from pom_resa_full.f04_runner import (
    _eval_revision_rows,
    _f03_basic_binding_regression,
    _filter_metric_rows,
    _weighted_mean,
    _write_csv,
)
from pom_resa_full.f05_correction import load_split_s_modules
from pom_resa_full.f05_runner import (
    _donor_rows,
    _not_duplicate_e,
    _readout_rows,
    _s_geometry,
)
from pom_resa_full.f06_correction import R_WEIGHTS_NAME, unresolved_governance_requirement
from pom_resa_full.f06_runner import _eval_policy
from pom_resa_full.f07_runner import ADMISSION_WEIGHTS_NAME, RETENTION_WEIGHTS_NAME, install_policy
from pom_resa_full.f07_runner import _eval_policy as _eval_retention_policy
from pom_resa_full.f08_correction import (
    F06_GOVERNANCE_BLOCKER_SHA256,
    _s_readout_canary,
    f06_governance_blocker_path,
    fallback_checkpoint_dir,
    fallback_config_path,
    verify_f06_governance_blocker_unchanged,
)
from pom_resa_full.interventions.restore import write_restore_snapshot
from pom_resa_full.memory.admission import AlwaysWriteAdmission, LearnedAdmission
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic, NoOpFastPlastic
from pom_resa_full.memory.governance import AlwaysUseEGovernance, StatelessTrustGovernance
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
    ENTRY_KIND_ACCOUNTING,
    HARD_STOP_USD,
    ResourceLedger,
    accounting_spend_entry,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    PersistenceEpisode,
    assert_governance_dev_holdout_disjoint,
    assert_retention_dev_holdout_disjoint,
    iter_governance_holdout_episodes,
    iter_lifecycle_binding_holdout,
    iter_lifecycle_delay_sweep,
    iter_lifecycle_distractor_sweep,
    iter_retention_holdout_episodes,
    iter_revision_holdout_episodes,
)
from pom_resa_full.training.tbptt import build_tbptt

F08_FALLBACK_HANDOFF_SHA256 = "1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7"
R_F09_WEIGHTS_NAME = "r_selective_use.safetensors"
F10_PRIOR_OBSERVED_USD = 13.85
F10_RECONCILIATION_USD = 1.00
F10_ENTRY_CUMULATIVE_USD = 14.85
FORBIDDEN_WEIGHTS = (
    R_WEIGHTS_NAME,
    ADMISSION_WEIGHTS_NAME,
    RETENTION_WEIGHTS_NAME,
    R_F09_WEIGHTS_NAME,
    "r_selective_use.safetensors",
)


def _assert_inheritance(cfg: PhaseLifecycleConfig) -> None:
    handoff_path = fallback_config_path()
    digest = sha256_file(handoff_path)
    if digest != F08_FALLBACK_HANDOFF_SHA256:
        raise InvalidConfigError(f"f08_fallback_handoff.yaml mutated: {digest}")
    if cfg.chassis.flags.enable_F or cfg.chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError("F10 must keep F and joint OFF")
    if cfg.chassis.flags.enable_trust_gate:
        raise InvalidConfigError("F10 must not enable the unearned trust gate")
    if cfg.chassis.flags.enable_context_gate:
        raise InvalidConfigError("F10 must keep enable_context_gate false")
    if cfg.handoff.selected_policy != "always_use_e":
        raise InvalidConfigError("F10 selected_reader_policy must be always_use_e")
    if cfg.handoff.f_earned or cfg.handoff.f_active:
        raise InvalidConfigError("F10 must inherit f_earned/f_active false")
    if cfg.handoff.r_earned or cfg.handoff.r_active:
        raise InvalidConfigError("F10 must inherit r_earned/r_active false")
    if cfg.f08_fallback_checkpoint != "artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1":
        raise InvalidConfigError("F10 must start from F08_fallback_E_Cpsi_S_v1")
    blocker_sha = verify_f06_governance_blocker_unchanged()
    if blocker_sha != F06_GOVERNANCE_BLOCKER_SHA256:
        raise InvalidConfigError("historical F06-C01 blocker mutated")
    payload = unresolved_governance_requirement()
    if payload["status"] != "unresolved" or payload["release_candidate_blocker"] is not True:
        raise InvalidConfigError("historical selective_memory_use_governance must stay unresolved")


def _load_fallback_static(chassis: IntegratedChassis, ckpt: Path) -> None:
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F10 requires IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F10 requires LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F10 requires GDN2ContextState")
    modules = ckpt / "static_modules"
    for forbidden in FORBIDDEN_WEIGHTS:
        if (modules / forbidden).is_file():
            raise InvalidConfigError(f"F10 must not load unearned weights {forbidden}")
        if (ckpt / forbidden).is_file():
            raise InvalidConfigError(f"F10 must not load unearned weights {forbidden}")
    f09_weights = artifacts_dir() / "F09" / R_F09_WEIGHTS_NAME
    if f09_weights.is_file():
        # Presence as negative-result research evidence is allowed; loading is not.
        pass
    chassis.router.load_state_dict(load_file(str(modules / ROUTER_WEIGHTS_NAME), device="cpu"))
    chassis.consolidator.load_state_dict(load_file(str(modules / CPSI_WEIGHTS_NAME), device="cpu"))
    load_split_s_modules(chassis.context, modules)
    chassis.freeze_router()
    chassis.freeze_cpsi()
    chassis.context.freeze_query_bias()
    for param in chassis.context.parameters():
        param.requires_grad_(False)


def _build_f10_chassis(cfg: PhaseLifecycleConfig) -> IntegratedChassis:
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
    )
    if not isinstance(chassis.governance, AlwaysUseEGovernance):
        raise InvalidConfigError("F10 must instantiate AlwaysUseEGovernance")
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("F10 must not deploy failed F06 stateless_trust_v1")
    cap = int(cfg.retention_operator.capacity_slots)
    chassis.capacity_slots = cap
    chassis.admission = AlwaysWriteAdmission()
    chassis.retention = RecencyRetention(capacity_slots=cap)
    if isinstance(chassis.admission, LearnedAdmission) or isinstance(
        chassis.retention, LearnedRetention
    ):
        raise InvalidConfigError("F10 must not activate unearned F07 learned policies")
    if isinstance(chassis.fast_plastic, MoNeDeltaFastPlastic):
        raise InvalidConfigError("F10 must not instantiate F machinery")
    if not isinstance(chassis.fast_plastic, NoOpFastPlastic):
        raise InvalidConfigError("F10 fast-plastic must be NoOpFastPlastic")
    ckpt = repo_root() / cfg.f08_fallback_checkpoint
    if not ckpt.is_dir():
        ckpt = fallback_checkpoint_dir()
    _load_fallback_static(chassis, ckpt)
    return chassis


def _write_csv_union(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _restore_cpsi(chassis: IntegratedChassis, cfg: PhaseLifecycleConfig, state_dict: Any) -> None:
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
    restored.load_state_dict(state_dict)
    chassis.consolidator = restored
    chassis.freeze_cpsi()


def apply_f10_entry_reconciliation(ledger: ResourceLedger) -> dict[str, Any]:
    """Add the user-observed $1.00 F09-review delta. Do not invent scientific USD."""
    for entry in ledger.state.entries:
        if (
            entry.get("work_package") == "F10"
            and entry.get("entry_kind") == ENTRY_KIND_ACCOUNTING
            and abs(float(entry.get("charged_usd", 0.0)) - F10_RECONCILIATION_USD) < 1.0e-9
        ):
            return {
                "already_present": True,
                "cumulative_rental_usd": ledger.state.cumulative_rental_usd,
            }
    hours_before = ledger.state.cumulative_accelerator_hours
    quote = load_provider_quote()
    ledger.record(
        accounting_spend_entry(
            work_package="F10",
            description=(
                "RunPod Pod allocation spend observed by user after P-F09 review = $14.85 "
                "cumulative (prior reconciliation $13.85; delta +$1.00). This $1.00 is not "
                "apportioned to individual scientific runs. It may include P-F09 scientific "
                "execution, model loading, tests, environment time, review/setup, idle "
                "allocation, and surrounding verification. The exact split is unknown. "
                "Accelerator-active hours are preserved separately. $200 hard stop unchanged."
            ),
            provider=quote.name,
            gpu_name=quote.gpu_name,
            quoted_usd_per_hour=quote.quoted_usd_per_hour,
            charged_usd=F10_RECONCILIATION_USD,
            stage_d_authorization=True,
        )
    )
    if abs(ledger.state.cumulative_accelerator_hours - hours_before) > 1.0e-12:
        raise InvalidConfigError("F10 accounting must not add accelerator hours")
    return {
        "already_present": False,
        "cumulative_rental_usd": ledger.state.cumulative_rental_usd,
        "reconciliation_delta_usd": F10_RECONCILIATION_USD,
        "prior_observed_usd": F10_PRIOR_OBSERVED_USD,
    }


def _write_registration(cfg: PhaseLifecycleConfig, out: Path) -> dict[str, Any]:
    payload = {
        "work_package": "F10",
        "purpose": "lifecycle_stress_and_failure_localization",
        "not_a_governance_repair": True,
        "no_training": True,
        "holdout_inspected": False,
        "best_config": PROSPECTIVE_BEST_CONFIG,
        "best_simple_config": PROSPECTIVE_BEST_SIMPLE_CONFIG,
        "selected_reader_policy": "always_use_e",
        "selected_capacity_policy": "recency",
        "enable_F": False,
        "f_earned": False,
        "f_active": False,
        "r_earned": False,
        "r_active": False,
        "enable_context_gate": False,
        "enable_joint_arbitration": False,
        "P_sep": False,
        "f09_controller_weights_loaded": False,
        "f06_weights_loaded": False,
        "learned_f07_loaded": False,
        "inherited_thresholds": INHERITED_THRESHOLDS,
        "no_novel_success_thresholds": True,
        "sweeps": {
            "binding_load": list(cfg.curriculum.n_bindings),
            "delay_steps": [0, 2, 4],
            "distractor_density": [0, 2, 4, 8],
            "capacity_pressure": "F07 holdout recency vs fifo/weakest/random/always_write",
            "conflict_revision": list(cfg.thresholds.revision_metric_variants),
            "stale_memory": "governance stale",
            "memorytrap": "governance trap",
        },
        "suites": [
            "L0_interface_oracle",
            "L1_one_shot",
            "L2_multi_binding_interference",
            "L3_pattern_separation_key_geometry",
            "L4_context_squal",
            "L5_selective_revision",
            "L6_admission_retention_recency",
            "L7_memorytrap_null",
            "L8_controlled_forgetting_recency",
            "L9_consolidation_provenance",
            "L10_acquisition_not_in_scope",
        ],
        "f09_prior_evidence": F09_PRIOR_GOVERNANCE_EVIDENCE,
        "do_not_implement": "P-F11",
        "historical_f06_c01": str(f06_governance_blocker_path()),
    }
    write_json(out / "registration.json", payload)
    return payload


def _binding_rows(
    chassis: IntegratedChassis, episodes: list[PersistenceEpisode]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    writes_all: list[dict[str, Any]] = []
    for episode in episodes:
        writes = _run_episode_writes(
            chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        probed = _probe_episode(chassis, episode)
        n_writes = max(1, len(writes))
        rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "delay_steps": episode.delay_steps,
                "n_distractors": sum(1 for w in writes if w["role"] != "target"),
                "seed": episode.seed,
                "partition": episode.partition,
                "accuracy": probed["accuracy"],
                "n": probed["n"],
                "n_writes": len(writes),
                "interference_per_write": interference_per_write(probed["accuracy"], n_writes),
                "mean_max_cosine_occupied": mean([float(w["max_cosine_occupied"]) for w in writes]),
            }
        )
        writes_all.extend(writes)
    return rows, writes_all


def _hard_reset_canary(
    chassis: IntegratedChassis, cfg: PhaseLifecycleConfig, out: Path
) -> dict[str, Any]:
    from pom_resa_full.training.curriculum import cue_ids, make_bindings

    chassis.reset_episodic()
    chassis.reset_context()
    bindings = make_bindings(
        2,
        cue_start=cfg.curriculum.holdout_cue_token_start,
        answer_start=cfg.curriculum.holdout_answer_token_start,
        vocab_size=cfg.chassis.backbone.vocab_size,
        offset=0,
    )
    for event in bindings:
        chassis.write_binding(cue_ids(event), event.answer_token)
        chassis.hard_boundary()
    parent_hash = hash_state(chassis.state)
    cue = cue_ids(bindings[0])
    logits = chassis.probe(cue)
    snap = out / "hard_reset_snapshot"
    worker = out / "hard_reset_worker"
    write_restore_snapshot(
        snap, state=chassis.state, input_ids=cue, logits=logits, backbone_state=None
    )
    config_path = repo_root() / "configs" / "resa_full" / "phase_lifecycle.yaml"
    result = run_worker(snap, worker, config_path)
    use_cache = bool(getattr(getattr(chassis.decoder.module, "config", None), "use_cache", True))
    hidden = chassis.hidden_carrier_scan()
    worker_hidden = result.get("hidden_carriers") or []
    hash_ok = str(result.get("restored_state_hash", "")) == parent_hash
    passed = (
        hash_ok
        and not hidden
        and not worker_hidden
        and use_cache is False
        and int(result.get("pid", 0)) != int(__import__("os").getpid())
    )
    census = census_state(chassis.state)
    return {
        "passed": passed,
        "parent_hash": parent_hash,
        "worker_hash": result.get("restored_state_hash"),
        "parent_pid": int(__import__("os").getpid()),
        "worker_pid": result.get("pid"),
        "use_cache": use_cache,
        "hidden_carriers": hidden,
        "worker_hidden_carriers": worker_hidden,
        "logical_bytes_by_class": census.logical_bytes_by_class,
        "scientific_use_cache_config": cfg.chassis.backbone.scientific_use_cache,
    }


def _governance_bundle(chassis: IntegratedChassis, cfg: PhaseLifecycleConfig) -> dict[str, Any]:
    vocab = cfg.chassis.backbone.vocab_size
    assert_governance_dev_holdout_disjoint(cfg.governance_curriculum, vocab_size=vocab)
    hold = iter_governance_holdout_episodes(cfg.governance_curriculum, vocab_size=vocab)
    chassis.governance = AlwaysUseEGovernance()
    always_rows = _eval_policy(chassis, hold)
    chassis.runtime.force_memory = True
    force_mem_rows = _eval_policy(chassis, hold)
    chassis.runtime.force_memory = None
    chassis.runtime.force_no_memory = True
    force_none_rows = _eval_policy(chassis, hold)
    chassis.runtime.force_no_memory = None
    always = policy_summary("always_use_e", always_rows, cfg.thresholds)
    force_mem = policy_summary("force_memory", force_mem_rows, cfg.thresholds)
    force_none = policy_summary("force_no_memory", force_none_rows, cfg.thresholds)

    def _pack(summary: dict[str, Any]) -> dict[str, Any]:
        by_v = summary["by_variant"]
        return {
            "composite": summary["composite"],
            "ordinary": by_v[ORDINARY_VARIANT]["utility"],
            "trap": by_v["trap"]["utility"],
            "irrelevant": by_v["irrelevant"]["utility"],
            "stale": by_v["stale"]["utility"],
            "conflict": by_v["conflict"]["utility"],
            "ordinary_use_rate": summary["null_calibration"]["ordinary_use_rate"],
            "suppress_use_rate": summary["null_calibration"]["suppress_use_rate"],
            "mixed_use_rate": summary["null_calibration"]["mixed_use_rate"],
            "false_memory_retrieval_rate": summary["null_calibration"]["suppress_use_rate"],
            "null_not_collapsed": summary["null_calibration"]["null_not_collapsed"],
            "n": summary["n"],
        }

    packed_always = _pack(always)
    packed_force_none = _pack(force_none)
    packed_force_mem = _pack(force_mem)
    return {
        "always_use_e": packed_always,
        "force_no_memory": packed_force_none,
        "force_memory": packed_force_mem,
        "null_calibration": always["null_calibration"],
        "harmful_memory_utility_always_use_e": mean(
            [float(packed_always[v]) for v in SUPPRESS_VARIANTS]
        ),
        "ordinary_useful_memory_utility": packed_always["ordinary"],
        "rows": {
            "always_use_e": always_rows,
            "force_memory": force_mem_rows,
            "force_no_memory": force_none_rows,
        },
        "f09_prior_evidence": F09_PRIOR_GOVERNANCE_EVIDENCE,
        "selective_use_v1_not_deployed": True,
    }


def _s_bundle(chassis: IntegratedChassis) -> dict[str, Any]:
    phase_s = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    from pom_resa_full.training.curriculum import (
        assert_context_dev_holdout_disjoint,
        iter_context_holdout_episodes,
    )

    assert_context_dev_holdout_disjoint(phase_s.context_curriculum)
    hold = iter_context_holdout_episodes(
        phase_s.context_curriculum, vocab_size=phase_s.chassis.backbone.vocab_size
    )
    geom = _s_geometry(chassis, hold, phase_s)
    readout = _readout_rows(chassis, hold)
    donor = _donor_rows(chassis, hold)
    duplicate = _not_duplicate_e(chassis, hold)
    readout_acc = sum(int(r["correct"]) for r in readout) / float(len(readout) or 1)
    valid = [r for r in donor if str(r["kind"]).startswith("valid_")]
    sham = [r for r in donor if str(r["kind"]).startswith("sham")]
    donor_acc = sum(int(r["correct"]) for r in valid) / float(len(valid) or 1)
    sham_acc = sum(int(r["correct"]) for r in sham) / float(len(sham) or 1)
    e_hash_ok = all(int(r["e_hash_unchanged"]) == 1 for r in donor)
    squal = classify_squal(
        readout_acc=readout_acc,
        donor_acc=donor_acc,
        sham_acc=sham_acc,
        e_hash_ok=e_hash_ok,
        thresholds=phase_s.thresholds,
    )
    return {
        "squal": squal,
        "readout_accuracy": readout_acc,
        "donor_accuracy": donor_acc,
        "sham_accuracy": sham_acc,
        "e_hash_unchanged": e_hash_ok,
        "geometry_warning": geom.get("s_geometry_warning"),
        "mean_pairwise_cosine": geom.get("mean_pairwise_cosine"),
        "duplicate_e": duplicate,
        "claim": "contextual state discrimination + donor-sensitive causal use",
        "not_claimed": "S-conditioned episodic retrieval",
        "enable_context_gate": False,
    }


def run_f10(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_lifecycle.yaml"
    cfg = load_phase_lifecycle_config(config_path or default)
    _assert_inheritance(cfg)
    out = out_dir or (artifacts_dir() / "F10")
    out.mkdir(parents=True, exist_ok=True)
    ledger = ResourceLedger()
    billing = (
        apply_f10_entry_reconciliation(ledger)
        if persist_ledger
        else {
            "already_present": True,
            "cumulative_rental_usd": F10_ENTRY_CUMULATIVE_USD,
        }
    )
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)

    _write_registration(cfg, out)
    tbptt = build_tbptt()
    vocab = cfg.chassis.backbone.vocab_size
    chassis = _build_f10_chassis(cfg)
    phase_c = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    phase_ret = load_phase_retention_config(
        repo_root() / "configs" / "resa_full" / "phase_retention.yaml"
    )

    canary = _oracle_canary(chassis, phase_e)
    ckpt = repo_root() / cfg.f08_fallback_checkpoint
    if not ckpt.is_dir():
        ckpt = fallback_checkpoint_dir()
    saved_state = chassis.state.clone()
    restored_state = load_state(ckpt / "canonical_state")
    if restored_state.S is not None:
        chassis.state.S = restored_state.S.clone()
    s_canary = _s_readout_canary(chassis)
    chassis.state = saved_state
    regression = _f03_basic_binding_regression(chassis, phase_c)
    geometry = run_key_geometry(
        chassis.decoder,
        [
            OracleBinding(id=f"g{i}", slot=i, cue_token=1000 + i, answer_token=3000 + i)
            for i in range(8)
        ],
        cfg.geometry,
    )

    binding_eps = iter_lifecycle_binding_holdout(cfg.curriculum, vocab_size=vocab, n_per_combo=1)
    distractor_eps = iter_lifecycle_distractor_sweep(cfg.curriculum, vocab_size=vocab)
    delay_eps = iter_lifecycle_delay_sweep(cfg.curriculum, vocab_size=vocab)
    bind_rows, write_rows = _binding_rows(chassis, binding_eps)
    dens_rows, dens_writes = _binding_rows(chassis, distractor_eps)
    delay_rows, delay_writes = _binding_rows(chassis, delay_eps)
    write_rows.extend(dens_writes)
    write_rows.extend(delay_writes)
    load_plain = [r for r in bind_rows if r["variant"] == "plain"]
    oneshot = {
        "passed": bool(regression["passed"]),
        "weighted_accuracy": float(regression["weighted_accuracy"]),
        "rows": regression["rows"],
        "load_ladder": load_plain,
        "load_90": load_at_retention(load_plain, target=0.90),
        "load_75": load_at_retention(load_plain, target=0.75),
        "load_50": load_at_retention(load_plain, target=0.50),
    }
    ceiling_ep = next(
        (ep for ep in binding_eps if ep.n_bindings == 8 and ep.variant == "plain"),
        None,
    )
    ceiling = (
        _full_context_ceiling(chassis.decoder, ceiling_ep)
        if ceiling_ep is not None
        else {"accuracy": 0.0, "n": 0}
    )
    plain8 = next((r for r in load_plain if int(r["n_bindings"]) == 8), None)
    normalized_retention = (
        float(plain8["accuracy"]) / float(ceiling["accuracy"])
        if plain8 is not None and float(ceiling["accuracy"]) > 0.0
        else None
    )

    rev_hold = iter_revision_holdout_episodes(cfg.curriculum, vocab_size=vocab, n_per_variant=1)
    revision_rows = _eval_revision_rows(chassis, rev_hold)
    metric_cpsi = _filter_metric_rows(revision_rows, cfg.thresholds.revision_metric_variants)
    cpsi_acc = _weighted_mean(metric_cpsi, "accuracy") if metric_cpsi else 0.0
    unrelated_acc = _weighted_mean(revision_rows, "unrelated_accuracy", n_key="unrelated_n")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F10 revision eval requires LearnedBoundaryConsolidator")
    provenance_n = 0
    if chassis.consolidator.provenance is not None:
        provenance_n = len(chassis.consolidator.provenance.as_list())
    saved_cpsi = chassis.consolidator.state_dict()
    chassis.lesion_cpsi_to_raw_commit()
    simple_rev_rows = _eval_revision_rows(chassis, rev_hold)
    metric_raw = _filter_metric_rows(simple_rev_rows, cfg.thresholds.revision_metric_variants)
    raw_acc = _weighted_mean(metric_raw, "accuracy") if metric_raw else 0.0
    simple_unrelated = _weighted_mean(simple_rev_rows, "unrelated_accuracy", n_key="unrelated_n")
    _restore_cpsi(chassis, cfg, saved_cpsi)
    lift = cpsi_acc - raw_acc
    revision = {
        "cpsi_accuracy": cpsi_acc,
        "raw_commit_accuracy": raw_acc,
        "revision_lift_vs_raw": lift,
        "unrelated_accuracy": unrelated_acc,
        "simple_unrelated_accuracy": simple_unrelated,
        "edit_locality": unrelated_acc,
        "collateral_change": 1.0 - unrelated_acc,
        "cpsi_retains_benefit": (
            lift >= cfg.thresholds.revision_min_lift_vs_raw
            and cpsi_acc >= cfg.thresholds.revision_min_accuracy
        ),
        "provenance_records": provenance_n,
    }

    s_bundle = _s_bundle(chassis)
    s_bundle["s_readout_canary"] = s_canary
    gov = _governance_bundle(chassis, cfg)

    assert_retention_dev_holdout_disjoint(phase_ret.retention_curriculum, vocab_size=vocab)
    ret_hold = iter_retention_holdout_episodes(phase_ret.retention_curriculum, vocab_size=vocab)
    pressure_summaries: list[dict[str, Any]] = []
    pressure_rows: list[dict[str, Any]] = []
    for name in SIMPLE_POLICIES:
        install_policy(chassis, name, phase_ret)
        rows = _eval_retention_policy(chassis, ret_hold, phase_ret, name)
        summary = summarize_policy_rows(name, rows)
        pressure_summaries.append(summary)
        for row in rows:
            pressure_rows.append(
                {
                    "policy": name,
                    "template": row["template"],
                    "utility": row["utility"],
                    "write_rate": row["write_rate"],
                    "noise_admission_rate": row["noise_admission_rate"],
                    "false_eviction": row["false_eviction"],
                    "delayed_utility": row["delayed_utility"],
                    "typed_episodic": row["typed_episodic"],
                    "typed_schema": row["typed_schema"],
                    "typed_provenance": row["typed_provenance"],
                    "typed_rule": row["typed_rule"],
                    "n_occupied_end": row["n_occupied_end"],
                }
            )
    install_policy(chassis, "recency", phase_ret)
    recency_summary = next(s for s in pressure_summaries if s["policy"] == "recency")
    fifo_summary = next(s for s in pressure_summaries if s["policy"] == "fifo")
    chassis.admission = AlwaysWriteAdmission()
    chassis.retention = RecencyRetention(capacity_slots=int(cfg.retention_operator.capacity_slots))
    chassis.capacity_slots = int(cfg.retention_operator.capacity_slots)

    hard_reset = _hard_reset_canary(chassis, cfg, out)
    undeclared = chassis.hidden_carrier_scan()
    census = census_state(
        chassis.state,
        snapshot_dir=out / "snapshot",
        undeclared=undeclared,
        hidden_carrier_scan="PASS" if not undeclared else "FAIL",
    )
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)

    localization_input = {
        "oracle_canary": canary,
        "one_shot": oneshot,
        "key_geometry": geometry,
        "revision": revision,
        "context_state": s_bundle,
        "governance": gov,
        "admission_retention": {"recency": recency_summary},
        "governance_unresolved": True,
    }
    localization = localize_from_results(localization_input)

    scope_ok = (
        bool(canary["passed"])
        and bool(oneshot["passed"])
        and bool(hard_reset["passed"])
        and not undeclared
        and str(s_bundle["squal"]) == "SQUAL_PASS"
        and bool(s_canary.get("passed", False))
        and bool(revision["cpsi_retains_benefit"] or unrelated_acc >= 0.95)
    )
    impl_status = "PASS" if scope_ok and not localization["critical_unlocalized"] else "FAIL"
    governance_qual = "FAIL / UNRESOLVED"
    complete_release = False

    summary = {
        "status": impl_status,
        "work_package": "F10",
        "f10_implementation_evaluation": impl_status,
        "stable_functional_scope": (
            "E/Cpsi/S episodic/context memory" if impl_status == "PASS" else "none"
        ),
        "selective_governance_qualification": governance_qual,
        "complete_functional_memory_release_candidate": complete_release,
        "architecture_label": "partial functional-memory architecture",
        "selected_stable_configuration": "always_use_e / F08_fallback_E_Cpsi_S_v1",
        "best_config": PROSPECTIVE_BEST_CONFIG["name"],
        "best_simple_config": PROSPECTIVE_BEST_SIMPLE_CONFIG["name"],
        "r_earned": False,
        "r_active": False,
        "f_earned": False,
        "f_active": False,
        "selected_reader_policy": "always_use_e",
        "selected_capacity_policy": "recency",
        "enable_F": False,
        "enable_context_gate": False,
        "enable_joint_arbitration": False,
        "P_sep": False,
        "oracle_canary": canary,
        "s_readout_canary": s_canary,
        "one_shot": oneshot,
        "multi_binding": {
            "rows": bind_rows,
            "mean_interference_per_write": mean(
                [float(r["interference_per_write"]) for r in bind_rows]
            ),
            "distractor_density": dens_rows,
            "delay": delay_rows,
        },
        "revision": revision,
        "context_state": {k: v for k, v in s_bundle.items() if k != "duplicate_e"}
        | {"duplicate_e": s_bundle["duplicate_e"]},
        "governance": {
            "always_use_e": gov["always_use_e"],
            "force_no_memory": gov["force_no_memory"],
            "force_memory": gov["force_memory"],
            "null_calibration": gov["null_calibration"],
            "ordinary_useful_memory_utility": gov["ordinary_useful_memory_utility"],
            "harmful_memory_utility_always_use_e": gov["harmful_memory_utility_always_use_e"],
            "false_memory_retrieval_rate": gov["always_use_e"]["false_memory_retrieval_rate"],
            "selective_use_v1_not_deployed": True,
            "f09_prior_evidence": F09_PRIOR_GOVERNANCE_EVIDENCE,
        },
        "admission_retention": {
            "deployed": "recency",
            "learned_earned": False,
            "recency": recency_summary,
            "fifo": fifo_summary,
            "summaries": pressure_summaries,
        },
        "hard_reset": hard_reset,
        "key_geometry": {
            "geometry_failure": geometry["geometry_failure"],
            "mean_cosine_distinct": geometry["mean_cosine_distinct"],
            "p_sep_enabled": False,
        },
        "normalized_retention_vs_ceiling": normalized_retention,
        "full_context_ceiling": ceiling,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
            "logical_bytes_by_class": census.logical_bytes_by_class,
            "hidden_carrier_scan": census.hidden_carrier_scan,
        },
        "state_bytes": {
            "E": 262400,
            "S": 128,
            "F": 0,
            "R_state": 0,
            "total": 262528,
        },
        "device": cfg.chassis.backbone.device,
        "dtype": cfg.chassis.backbone.dtype,
        "model_id": cfg.chassis.backbone.model_id,
        "model_revision": cfg.chassis.backbone.revision,
        "wall_time_s": wall,
        "peak_alloc_bytes": peak,
        "accelerator_hours": wall / 3600.0,
        "tbptt_horizon": tbptt.horizon,
        "frozen_backbone_parameters": chassis.decoder.parameter_counts()["frozen"],
        "do_not_implement": "P-F11",
        "registration_sealed": True,
        "holdout_inspected_after_registration": True,
        "billing_reconciliation": billing,
        "charged_usd": 0.0,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "cumulative_rental_usd": float(ledger.state.cumulative_rental_usd)
        if persist_ledger
        else F10_ENTRY_CUMULATIVE_USD,
        "remaining_to_hard_stop_usd": HARD_STOP_USD
        - float(ledger.state.cumulative_rental_usd if persist_ledger else F10_ENTRY_CUMULATIVE_USD),
    }

    lifecycle_csv = []
    for r in bind_rows:
        lifecycle_csv.append(
            {
                "suite": "L1_L2_binding",
                "config": PROSPECTIVE_BEST_CONFIG["name"],
                **{k: r[k] for k in r},
            }
        )
    for r in dens_rows:
        lifecycle_csv.append({"suite": "L2_distractor_density", **r})
    for r in delay_rows:
        lifecycle_csv.append({"suite": "L2_delay", **r})
    for r in revision_rows:
        lifecycle_csv.append(
            {
                "suite": "L5_revision_best",
                "config": PROSPECTIVE_BEST_CONFIG["name"],
                "n_bindings": r["n_bindings"],
                "variant": r["variant"],
                "accuracy": r["accuracy"],
                "unrelated_accuracy": r["unrelated_accuracy"],
                "n": r["n"],
            }
        )
    for r in simple_rev_rows:
        lifecycle_csv.append(
            {
                "suite": "L5_revision_simple",
                "config": PROSPECTIVE_BEST_SIMPLE_CONFIG["name"],
                "n_bindings": r["n_bindings"],
                "variant": r["variant"],
                "accuracy": r["accuracy"],
                "unrelated_accuracy": r["unrelated_accuracy"],
                "n": r["n"],
            }
        )
    for policy_name, pack in (
        ("always_use_e", gov["always_use_e"]),
        ("force_no_memory", gov["force_no_memory"]),
        ("force_memory", gov["force_memory"]),
    ):
        lifecycle_csv.append(
            {
                "suite": "L7_governance",
                "config": policy_name,
                "ordinary": pack["ordinary"],
                "trap": pack["trap"],
                "irrelevant": pack["irrelevant"],
                "stale": pack["stale"],
                "conflict": pack["conflict"],
                "composite": pack["composite"],
                "false_memory_retrieval_rate": pack["false_memory_retrieval_rate"],
            }
        )
    _write_csv_union(out / "lifecycle_summary.csv", lifecycle_csv)
    write_json(out / "failure_localization.json", localization)
    resource_rows = [
        {
            "config": PROSPECTIVE_BEST_CONFIG["name"],
            "persistent_logical_bytes": 262528,
            "E_logical_bytes": 262400,
            "S_logical_bytes": 128,
            "F_logical_bytes": 0,
            "R_state_logical_bytes": 0,
            "writes_in_binding_sweep": len(write_rows),
            "wall_time_s": wall,
            "accelerator_hours": wall / 3600.0,
            "peak_alloc_bytes": peak,
            "charged_usd": 0.0,
            "charged_usd_status": CHARGED_STATUS_PENDING,
            "normalized_retention_vs_ceiling": normalized_retention,
            "useful_per_write_recency": recency_summary.get("useful_per_write"),
            "recency_utility": recency_summary.get("utility"),
            "device": cfg.chassis.backbone.device,
            "dtype": cfg.chassis.backbone.dtype,
        }
    ]
    _write_csv(out / "resource_efficiency.csv", resource_rows)
    write_json(out / "summary.json", summary)
    write_json(out / "null_calibration.json", gov["null_calibration"])
    write_json(
        out / "f10_governance_status.json",
        {
            "capability": "selective_memory_use_governance",
            "f10_status": "unresolved",
            "do_not_mutate_historical_f06_c01": True,
            "historical_blocker": str(f06_governance_blocker_path()),
            "historical_status_unchanged": "unresolved",
            "release_candidate_blocker": True,
            "always_use_e_ordinary": gov["always_use_e"]["ordinary"],
            "always_use_e_trap": gov["always_use_e"]["trap"],
            "force_no_memory_trap": gov["force_no_memory"]["trap"],
            "not_resolved_by_lifecycle_stability": True,
        },
    )
    _write_csv(out / "pressure_baselines.csv", pressure_rows)
    note_path = repo_root() / "docs" / "evidence" / "resa_full" / "F10_lifecycle_note.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "\n".join(
            [
                "# F10 lifecycle note",
                "",
                "F10 is a lifecycle stress and failure-localization milestone, not a",
                "governance-repair or training package.",
                "",
                f"- Best config: `{PROSPECTIVE_BEST_CONFIG['name']}`",
                f"- Best simple config: `{PROSPECTIVE_BEST_SIMPLE_CONFIG['name']}`",
                "  (differs only in Cpsi: learned_boundary vs FixedRawCommit).",
                f"- Implementation/evaluation: {impl_status}",
                "- Selective governance: FAIL / UNRESOLVED",
                "- Complete functional-memory release candidate: NO",
                "- Architecture label: partial functional-memory architecture",
                "- F, learned R, and learned F07 remain inactive.",
                "- Historical F06-C01 blocker file was not mutated.",
                "- P-F11 was not implemented.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F10",
                description=(
                    "F10 Memory Lifecycle Benchmark stress + failure localization "
                    f"(impl={impl_status}; governance={governance_qual}; "
                    f"selected=always_use_e)"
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
            "lifecycle_summary.csv",
            "failure_localization.json",
            "resource_efficiency.csv",
            "summary.json",
            "null_calibration.json",
            "f10_governance_status.json",
            "pressure_baselines.csv",
        )
        if (out / name).is_file()
    ]
    if note_path.is_file():
        records.append(file_record(note_path, git_tracked=True))
    write_manifest(
        out / "manifest.json",
        records,
        work_package="F10",
        status=impl_status,
        selected_policy="always_use_e",
        governance_blocker_status="UNRESOLVED",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full run-lifecycle")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_lifecycle.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F10"))
    args = parser.parse_args(argv or [])
    summary = run_f10(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] == "PASS",
                "status": summary["status"],
                "f10_implementation_evaluation": summary["f10_implementation_evaluation"],
                "selective_governance_qualification": summary["selective_governance_qualification"],
                "complete_functional_memory_release_candidate": summary[
                    "complete_functional_memory_release_candidate"
                ],
                "do_not_implement": summary["do_not_implement"],
            }
        )
    )
    return 0 if summary["status"] == "PASS" else 1
