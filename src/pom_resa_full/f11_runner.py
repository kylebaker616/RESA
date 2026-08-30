"""F11 evidence runner: POM causal autopsy + Acquisition-v1. No training."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import (
    PhaseLifecycleConfig,
    load_phase_causal_config,
    load_phase_e_config,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.acquisition import REGISTERED_ACQUISITION_CLAIMS, run_acquisition
from pom_resa_full.eval.causal import (
    REGISTERED_DONOR_CLAIMS,
    e_donor_rows,
    inactive_component_row,
    s_donor_rows,
)
from pom_resa_full.f01_runner import run_worker
from pom_resa_full.f03_runner import _oracle_canary, _peak_alloc_bytes
from pom_resa_full.f06_correction import unresolved_governance_requirement
from pom_resa_full.f08_correction import (
    F06_GOVERNANCE_BLOCKER_SHA256,
    fallback_checkpoint_dir,
    fallback_config_path,
    verify_f06_governance_blocker_unchanged,
)
from pom_resa_full.f10_runner import (
    F08_FALLBACK_HANDOFF_SHA256,
    FORBIDDEN_WEIGHTS,
    _build_f10_chassis,
    _write_csv_union,
)
from pom_resa_full.interventions.restore import write_restore_snapshot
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
    CHARGED_STATUS_PENDING,
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    cue_ids,
    iter_acquisition_holdout,
    iter_context_holdout_episodes,
    make_bindings,
)
from pom_resa_full.training.tbptt import build_tbptt

F11_CUMULATIVE_USD = 14.85


def _assert_inheritance(cfg: PhaseLifecycleConfig) -> None:
    digest = sha256_file(fallback_config_path())
    if digest != F08_FALLBACK_HANDOFF_SHA256:
        raise InvalidConfigError(f"f08_fallback_handoff.yaml mutated: {digest}")
    if cfg.chassis.work_package != "F11":
        raise InvalidConfigError("F11 pin work_package must be F11")
    if cfg.chassis.flags.enable_F or cfg.chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError("F11 must keep F and joint OFF")
    if cfg.chassis.flags.enable_trust_gate:
        raise InvalidConfigError("F11 must not enable the unearned trust gate")
    if cfg.chassis.flags.enable_context_gate:
        raise InvalidConfigError("F11 must keep enable_context_gate false")
    if cfg.handoff.selected_policy != "always_use_e":
        raise InvalidConfigError("F11 selected_reader_policy must be always_use_e")
    if cfg.handoff.f_earned or cfg.handoff.f_active:
        raise InvalidConfigError("F11 must inherit f_earned/f_active false")
    if cfg.handoff.r_earned or cfg.handoff.r_active:
        raise InvalidConfigError("F11 must inherit r_earned/r_active false")
    blocker_sha = verify_f06_governance_blocker_unchanged()
    if blocker_sha != F06_GOVERNANCE_BLOCKER_SHA256:
        raise InvalidConfigError("historical F06-C01 blocker mutated")
    payload = unresolved_governance_requirement()
    if payload["status"] != "unresolved" or payload["release_candidate_blocker"] is not True:
        raise InvalidConfigError("historical selective_memory_use_governance must stay unresolved")
    ckpt = repo_root() / cfg.f08_fallback_checkpoint
    modules = (ckpt if ckpt.is_dir() else fallback_checkpoint_dir()) / "static_modules"
    for forbidden in FORBIDDEN_WEIGHTS:
        if (modules / forbidden).is_file() or (ckpt / forbidden).is_file():
            raise InvalidConfigError(f"F11 must not load unearned weights {forbidden}")


def _write_registration(cfg: PhaseLifecycleConfig, out: Path) -> dict[str, Any]:
    payload = {
        "work_package": "F11",
        "purpose": "pom_causal_autopsy_and_acquisition_v1",
        "exploratory": True,
        "no_training": True,
        "holdout_inspected": False,
        "do_not_implement": "P-F12",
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
        "donor_claims": REGISTERED_DONOR_CLAIMS,
        "acquisition_claims": REGISTERED_ACQUISITION_CLAIMS,
        "no_novel_success_thresholds": True,
        "backbone": cfg.chassis.backbone.model_id,
        "revision": cfg.chassis.backbone.revision,
    }
    write_json(out / "registration.json", payload)
    return payload


def _hard_reset_canary(
    chassis: IntegratedChassis, cfg: PhaseLifecycleConfig, out: Path
) -> dict[str, Any]:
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
    config_path = repo_root() / "configs" / "resa_full" / "phase_causal.yaml"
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


def _summarize_donor(rows: list[dict[str, Any]]) -> dict[str, Any]:
    e_rows = [r for r in rows if r.get("component") == "E" and int(r.get("active", 0)) == 1]
    s_rows = [r for r in rows if r.get("component") == "S" and int(r.get("active", 0)) == 1]
    e_wrong = [r for r in e_rows if r["kind"] == "wrong_valid_donor"]
    e_sham = [r for r in e_rows if r["kind"] == "matched_sham"]
    e_neu = [r for r in e_rows if r["kind"] == "erasure_neutral"]
    e_swap = [r for r in e_rows if r["kind"] == "component_swap"]
    s_valid = [r for r in s_rows if str(r["kind"]).startswith("valid_")]
    s_sham = [r for r in s_rows if str(r["kind"]).startswith("sham")]
    e_pass = (
        bool(e_wrong)
        and all(int(r["correct"]) == 1 for r in e_wrong)
        and bool(e_sham)
        and all(int(r["correct"]) == 1 for r in e_sham)
        and bool(e_neu)
        and all(int(r["correct"]) == 1 for r in e_neu)
        and bool(e_swap)
        and all(int(r["follows_donor"]) == 1 for r in e_swap)
    )
    s_pass = (
        bool(s_valid)
        and (sum(int(r["follows_donor"]) for r in s_valid) / float(len(s_valid)) >= 0.875)
        and bool(s_sham)
        and (sum(int(r["follows_donor"]) for r in s_sham) / float(len(s_sham)) <= 0.625)
    )
    return {
        "e_donor_causal": "PASS" if e_pass else "FAIL",
        "s_donor_causal": "PASS" if s_pass else "FAIL",
        "f_donor_causal": "N/A",
        "r_state_donor_causal": "N/A",
        "any_active_donor_effect": bool(e_pass or s_pass),
        "e_wrong_valid_rate": (
            sum(int(r["follows_donor"]) for r in e_wrong) / float(len(e_wrong) or 1)
        ),
        "e_sham_follow_rate": (
            sum(int(r["follows_donor"]) for r in e_sham) / float(len(e_sham) or 1)
        ),
        "s_valid_rate": (sum(int(r["follows_donor"]) for r in s_valid) / float(len(s_valid) or 1)),
        "s_sham_follow_rate": (
            sum(int(r["follows_donor"]) for r in s_sham) / float(len(s_sham) or 1)
        ),
    }


def run_f11(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_causal.yaml"
    cfg = load_phase_causal_config(config_path or default)
    _assert_inheritance(cfg)
    out = out_dir or (artifacts_dir() / "F11")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.manual_seed_all(cfg.training.seed)

    _write_registration(cfg, out)
    _ = build_tbptt()
    vocab = cfg.chassis.backbone.vocab_size
    chassis = _build_f10_chassis(cfg)
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    canary = _oracle_canary(chassis, phase_e)

    cases = iter_acquisition_holdout(cfg.curriculum, vocab_size=vocab, n_cases=8)
    donor_rows: list[dict[str, Any]] = []
    for case in cases[:4]:
        donor_rows.extend(e_donor_rows(chassis, case.history_a, case.history_b, seed=case.seed))
    s_hold = iter_context_holdout_episodes(cfg.context_curriculum, vocab_size=vocab)
    donor_rows.extend(s_donor_rows(chassis, s_hold))
    donor_rows.append(inactive_component_row("F", reason="f_earned=false; enable_F=false"))
    donor_rows.append(inactive_component_row("R_state", reason="r_earned=false; no R_state"))
    donor_summary = _summarize_donor(donor_rows)

    acquisition = run_acquisition(chassis, cases)
    hard = _hard_reset_canary(chassis, cfg, out)
    census = census_state(chassis.state)

    e_ok = donor_summary["e_donor_causal"] == "PASS"
    acq_ok = acquisition["hx_c_claim_earned"] is True
    impl_ok = bool(canary.get("passed")) and bool(hard.get("passed"))
    if impl_ok and e_ok and acq_ok:
        status = "PASS"
    elif impl_ok and e_ok:
        status = "PARTIAL"
    else:
        status = "FAIL"

    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    quote = load_provider_quote()
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                quote,
                work_package="F11",
                description=(
                    "F11 POM causal autopsy + Acquisition-v1 "
                    f"(status={status}; e_donor={donor_summary['e_donor_causal']}; "
                    f"acquisition={acquisition['history_conditioned_acquisition']})"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )

    remaining = HARD_STOP_USD - F11_CUMULATIVE_USD
    summary = {
        "work_package": "F11",
        "status": status,
        "f11_implementation_evaluation": "PASS" if impl_ok else "FAIL",
        "donor_causal_e": donor_summary["e_donor_causal"],
        "donor_causal_s": donor_summary["s_donor_causal"],
        "history_conditioned_acquisition": acquisition["history_conditioned_acquisition"],
        "ordinary_memory_success": bool(canary.get("passed"))
        and bool(acquisition["ordinary_c_effect"]),
        "complete_functional_memory_release_candidate": False,
        "architecture_label": "partial functional-memory architecture",
        "selective_governance_qualification": "FAIL / UNRESOLVED",
        "selected_stable_configuration": "always_use_e / F08_fallback_E_Cpsi_S_v1",
        "do_not_implement": "P-F12",
        "oracle_canary": canary,
        "hard_reset": hard,
        "donor": donor_summary,
        "acquisition": {k: v for k, v in acquisition.items() if k not in {"rows", "mediation"}},
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "logical_bytes_by_class": census.logical_bytes_by_class,
            "hidden_carrier_scan": census.hidden_carrier_scan,
        },
        "state_bytes": {
            "E": census.logical_bytes_by_class.get("E", 0),
            "S": census.logical_bytes_by_class.get("S", 0),
            "F": 0,
            "R_state": 0,
            "total": census.total_logical_bytes,
        },
        "device": cfg.chassis.backbone.device,
        "dtype": cfg.chassis.backbone.dtype,
        "model_id": cfg.chassis.backbone.model_id,
        "model_revision": cfg.chassis.backbone.revision,
        "wall_time_s": wall,
        "accelerator_hours": hours,
        "peak_alloc_bytes": peak,
        "charged_usd": 0.0,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "cumulative_rental_usd": F11_CUMULATIVE_USD,
        "remaining_to_hard_stop_usd": remaining,
        "enable_F": False,
        "r_earned": False,
        "holdout_inspected_after_registration": True,
        "first_failing_dependency": (
            "history-conditioned acquisition (H×C interaction not earned)"
            if status == "PARTIAL"
            else ("oracle/hard-reset" if not impl_ok else "E donor causal effect")
        ),
    }
    _write_csv_union(out / "donor_matrix.csv", donor_rows)
    _write_csv_union(out / "acquisition_interaction.csv", acquisition["rows"])
    _write_csv_union(out / "mediation_controls.csv", acquisition["mediation"])
    write_json(out / "summary.json", summary)
    note_path = repo_root() / "docs" / "evidence" / "resa_full" / "F11_causal_note.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "\n".join(
            [
                "# F11 causal note",
                "",
                "F11 is a POM causal autopsy and Acquisition-v1 milestone. No training.",
                "",
                f"- Implementation/evaluation: {summary['f11_implementation_evaluation']}",
                f"- E donor-specific causal effect: {summary['donor_causal_e']}",
                f"- S donor-specific causal effect: {summary['donor_causal_s']}",
                f"- History-conditioned acquisition: {summary['history_conditioned_acquisition']}",
                f"- Ordinary memory success (separate): {summary['ordinary_memory_success']}",
                "- Complete functional-memory release candidate: NO",
                "- Architecture label: partial functional-memory architecture",
                "- F and R_state remain inactive and are not claimed.",
                "- Historical F06-C01 blocker file was not mutated.",
                "- P-F12 was not implemented.",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    records = [
        file_record(out / "registration.json", git_tracked=True),
        file_record(out / "donor_matrix.csv", git_tracked=True),
        file_record(out / "acquisition_interaction.csv", git_tracked=True),
        file_record(out / "mediation_controls.csv", git_tracked=True),
        file_record(out / "summary.json", git_tracked=True),
        file_record(note_path, git_tracked=True),
    ]
    write_manifest(
        out / "manifest.json",
        records,
        work_package="F11",
        status=status,
        selected_policy="always_use_e",
        governance_blocker_status="UNRESOLVED",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full run-causal")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_causal.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F11"))
    args = parser.parse_args(argv or [])
    summary = run_f11(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] in {"PASS", "PARTIAL"},
                "status": summary["status"],
                "f11_implementation_evaluation": summary["f11_implementation_evaluation"],
                "history_conditioned_acquisition": summary["history_conditioned_acquisition"],
                "do_not_implement": summary["do_not_implement"],
            }
        )
    )
    return 0 if summary["status"] in {"PASS", "PARTIAL"} else 1
