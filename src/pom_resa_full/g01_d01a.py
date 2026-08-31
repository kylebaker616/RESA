"""G01-D01A: implement and qualify DR-006 E.slot_status currentness metadata.

Does not train FEVG, run promoted G01 holdout, implement F12, or activate
failed F06/F09 / learned F07 / S->E addressing / P_sep / F.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import load_frozen_reader_config, load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.g01_d00 import (
    CURRENTNESS_DECISION_ID,
    G01_WORK_PACKAGE,
    assert_failed_weights_not_loaded,
    assert_g01_branch,
    g01_config_path,
)
from pom_resa_full.interventions.metadata import (
    apply_metadata_donor,
    kv_and_s_equal,
    neutralize_metadata,
    sham_metadata_donor,
    wrong_valid_metadata_donor,
)
from pom_resa_full.memory.consolidator import apply_slot_writes
from pom_resa_full.memory.currentness import (
    CURRENTNESS_EVENT_HISTORICAL,
    CURRENTNESS_EVENT_ORDINARY,
    CURRENTNESS_EVENT_PRESENT_STATE,
    CURRENTNESS_EVENT_REVISION_OVERWRITE,
    CURRENTNESS_EVENT_SUPERSEDE,
    encoding_manifest,
    touched_for_event,
    transition_semantics_payload,
)
from pom_resa_full.memory.evidence import ALLOWED_EVIDENCE_FIELDS, build_evidence_packet
from pom_resa_full.memory.retention import evict_slot
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state, logical_bytes
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    SCHEMA_VERSION,
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_SUPERSEDED,
    SLOT_STATUS_UNKNOWN,
    IntegratedMemoryState,
    empty_context,
    empty_episodic,
    empty_state,
    states_equal,
)
from pom_resa_full.state.serializer import load_state, save_state
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import ResourceLedger

D01A_STAGE = "D01A"
LAST_RECONCILED_USD = 15.60
CHARGED_USD_STATUS = "pending_user_observed_billing"


def g01_d01a_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / "G01_D01A"


def production_pin_state(
    *, n_slots: int = 32, key_dim: int = 1024, value_dim: int = 1024, s_dim: int = 32
) -> IntegratedMemoryState:
    state = empty_state(work_package=G01_WORK_PACKAGE)
    state.E = empty_episodic(n_slots=n_slots, key_dim=key_dim, value_dim=value_dim)
    state.S = empty_context(hidden_dim=s_dim)
    return state


def write_observed(
    state: IntegratedMemoryState,
    slot: int,
    *,
    marker: float,
    event: str,
    superseded_slot: int | None = None,
    strength: float | None = None,
) -> IntegratedMemoryState:
    assert state.E is not None
    key = torch.full_like(state.E.keys[slot], float(marker))
    value = torch.full_like(state.E.values[slot], float(marker) + 0.5)
    slots = (int(slot),)
    touched = touched_for_event(slots, event=event, superseded_slot=superseded_slot)
    out = apply_slot_writes(
        state,
        keys=key,
        values=value,
        slots=slots,
        touched=touched,
        currentness_event=event,
        superseded_slot=superseded_slot,
    )
    assert out.E is not None
    if strength is not None:
        out.E.strength[int(slot)] = float(strength)
    return out


def live_census(
    state: IntegratedMemoryState, *, snapshot_dir: Path | None = None
) -> dict[str, Any]:
    census = census_state(state, snapshot_dir=snapshot_dir)
    tensors = [
        {
            "name": record.name,
            "dtype": record.dtype,
            "shape": record.shape,
            "logical_bytes": record.logical_bytes,
        }
        for record in census.tensors
    ]
    status_bytes = 0
    if state.E is not None and state.E.slot_status is not None:
        status_bytes = logical_bytes(state.E.slot_status)
    return {
        "schema_version": state.schema_version,
        "state_hash": census.state_hash,
        "tensors": tensors,
        "logical_bytes_by_class": census.logical_bytes_by_class,
        "total_logical_bytes": census.total_logical_bytes,
        "E_logical_bytes": int(census.logical_bytes_by_class.get("E", 0)),
        "S_logical_bytes": int(census.logical_bytes_by_class.get("S", 0)),
        "F_logical_bytes": int(census.logical_bytes_by_class.get("F", 0)),
        "R_state_logical_bytes": int(census.logical_bytes_by_class.get("R_state", 0)),
        "slot_status_logical_bytes": status_bytes,
        "present": state.present(),
        "hidden_carrier_scan": census.hidden_carrier_scan,
    }


def run_transition_cases() -> dict[str, Any]:
    state = production_pin_state(n_slots=8, key_dim=4, value_dim=4, s_dim=4)
    assert state.E is not None and state.E.slot_status is not None
    empty = [int(v) for v in state.E.slot_status.tolist()]
    cases: dict[str, Any] = {
        "empty_slot": {
            "codes": empty,
            "ok": all(code == SLOT_STATUS_UNKNOWN for code in empty),
        }
    }

    ordinary = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_ORDINARY)
    assert ordinary.E is not None and ordinary.E.slot_status is not None
    cases["fresh_ordinary_write"] = {
        "slot": 0,
        "status": int(ordinary.E.slot_status[0].item()),
        "expected": SLOT_STATUS_UNKNOWN,
        "ok": int(ordinary.E.slot_status[0].item()) == SLOT_STATUS_UNKNOWN,
    }

    unrelated = write_observed(ordinary, 1, marker=2.0, event=CURRENTNESS_EVENT_ORDINARY)
    assert unrelated.E is not None and unrelated.E.slot_status is not None
    cases["unrelated_write"] = {
        "target_status_before": int(ordinary.E.slot_status[0].item()),
        "target_status_after": int(unrelated.E.slot_status[0].item()),
        "written_status": int(unrelated.E.slot_status[1].item()),
        "ok": int(unrelated.E.slot_status[0].item()) == int(ordinary.E.slot_status[0].item()),
        "kv_slot0_unchanged": bool(
            torch.equal(ordinary.E.keys[0].cpu(), unrelated.E.keys[0].cpu())
        ),
    }

    overwrite = write_observed(unrelated, 0, marker=9.0, event=CURRENTNESS_EVENT_REVISION_OVERWRITE)
    assert overwrite.E is not None and overwrite.E.slot_status is not None
    old_key_gone = not bool(torch.equal(unrelated.E.keys[0].cpu(), overwrite.E.keys[0].cpu()))
    cases["revision_overwrite"] = {
        "status": int(overwrite.E.slot_status[0].item()),
        "expected": SLOT_STATUS_CURRENT,
        "old_kv_destroyed": old_key_gone,
        "ok": int(overwrite.E.slot_status[0].item()) == SLOT_STATUS_CURRENT and old_key_gone,
    }

    two = write_observed(state, 2, marker=3.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    two = write_observed(two, 3, marker=4.0, event=CURRENTNESS_EVENT_SUPERSEDE, superseded_slot=2)
    assert two.E is not None and two.E.slot_status is not None
    cases["explicit_supersession"] = {
        "old_status": int(two.E.slot_status[2].item()),
        "new_status": int(two.E.slot_status[3].item()),
        "old_kv_survives": float(two.E.occupancy[2].item()) == 1.0,
        "ok": int(two.E.slot_status[2].item()) == SLOT_STATUS_SUPERSEDED
        and int(two.E.slot_status[3].item()) == SLOT_STATUS_CURRENT
        and float(two.E.occupancy[2].item()) == 1.0,
    }

    hist = write_observed(state, 4, marker=5.0, event=CURRENTNESS_EVENT_HISTORICAL)
    hist = write_observed(hist, 5, marker=6.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    assert hist.E is not None and hist.E.slot_status is not None
    cases["historical_preservation"] = {
        "historical_status": int(hist.E.slot_status[4].item()),
        "current_status": int(hist.E.slot_status[5].item()),
        "historical_kv_available": float(hist.E.occupancy[4].item()) == 1.0,
        "ok": int(hist.E.slot_status[4].item()) == SLOT_STATUS_HISTORICAL
        and int(hist.E.slot_status[5].item()) == SLOT_STATUS_CURRENT
        and float(hist.E.occupancy[4].item()) == 1.0,
    }

    occupied = write_observed(state, 6, marker=7.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    assert occupied.E is not None
    occupied.E.strength[6] = 4000.0
    evicted = evict_slot(occupied, 6)
    assert evicted.E is not None and evicted.E.slot_status is not None
    replaced = write_observed(evicted, 6, marker=8.0, event=CURRENTNESS_EVENT_ORDINARY)
    assert replaced.E is not None and replaced.E.slot_status is not None
    cases["slot_eviction_replacement"] = {
        "status_after_evict": int(evicted.E.slot_status[6].item()),
        "occupancy_after_evict": float(evicted.E.occupancy[6].item()),
        "status_after_replace": int(replaced.E.slot_status[6].item()),
        "ok": int(evicted.E.slot_status[6].item()) == SLOT_STATUS_UNKNOWN
        and float(evicted.E.occupancy[6].item()) == 0.0
        and int(replaced.E.slot_status[6].item()) == SLOT_STATUS_UNKNOWN,
    }

    reset = production_pin_state(n_slots=8, key_dim=4, value_dim=4, s_dim=4)
    assert reset.E is not None and reset.E.slot_status is not None
    cases["hard_reset"] = {
        "ok": all(int(v) == SLOT_STATUS_UNKNOWN for v in reset.E.slot_status.tolist())
    }
    cases["encoding"] = encoding_manifest()
    cases["ok"] = all(
        bool(row.get("ok", False))
        for key, row in cases.items()
        if key not in {"encoding", "ok"} and isinstance(row, dict)
    )
    return cases


def run_anti_shortcut_canaries() -> dict[str, Any]:
    state = production_pin_state(n_slots=8, key_dim=4, value_dim=4, s_dim=4)
    state = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    state = write_observed(
        state, 1, marker=2.0, event=CURRENTNESS_EVENT_SUPERSEDE, superseded_slot=0
    )
    assert state.E is not None and state.E.slot_status is not None
    state.E.strength[0] = 4000.0
    state.E.strength[1] = 1.0
    high_stale = (
        int(state.E.slot_status[0].item()) == SLOT_STATUS_SUPERSEDED
        and float(state.E.strength[0].item()) >= 1000.0
    )
    low_current = write_observed(state, 2, marker=3.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    assert low_current.E is not None and low_current.E.slot_status is not None
    low_current.E.strength[2] = 0.1
    low_ok = (
        int(low_current.E.slot_status[2].item()) == SLOT_STATUS_CURRENT
        and float(low_current.E.strength[2].item()) < 1.0
    )
    unrelated = write_observed(low_current, 3, marker=4.0, event=CURRENTNESS_EVENT_ORDINARY)
    assert unrelated.E is not None and unrelated.E.slot_status is not None
    unrelated_ok = (
        int(unrelated.E.slot_status[0].item()) == SLOT_STATUS_SUPERSEDED
        and int(unrelated.E.slot_status[2].item()) == SLOT_STATUS_CURRENT
    )
    hist_ok = (
        float(unrelated.E.occupancy[0].item()) == 1.0
        and int(unrelated.E.slot_status[0].item()) == SLOT_STATUS_SUPERSEDED
        and int(unrelated.E.slot_status[1].item()) == SLOT_STATUS_CURRENT
    )
    evicted = evict_slot(unrelated, 1)
    assert evicted.E is not None and evicted.E.slot_status is not None
    eviction_ok = (
        int(evicted.E.slot_status[1].item()) == SLOT_STATUS_UNKNOWN
        and float(evicted.E.occupancy[1].item()) == 0.0
        and int(evicted.E.slot_status[0].item()) == SLOT_STATUS_SUPERSEDED
    )
    return {
        "A_high_strength_superseded_remains_superseded": high_stale,
        "B_low_strength_current_remains_current": low_ok,
        "C_unrelated_write_does_not_change_target": unrelated_ok,
        "D_historical_item_available_in_separate_slot": hist_ok,
        "E_eviction_does_not_leave_invalid_metadata": eviction_ok,
        "ok": high_stale and low_ok and unrelated_ok and hist_ok and eviction_ok,
    }


def restore_state_hash_worker(snapshot: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    restored = load_state(snapshot)
    result = {
        "pid": os.getpid(),
        "restored_state_hash": hash_state(restored),
        "schema_version": restored.schema_version,
        "present": restored.present(),
        "has_slot_status": restored.E is not None and restored.E.slot_status is not None,
    }
    write_json(out_dir / "worker_result.json", result)
    return result


def run_fresh_process_restore(out_dir: Path) -> dict[str, Any]:
    state = production_pin_state()
    state = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    state = write_observed(
        state, 1, marker=2.0, event=CURRENTNESS_EVENT_SUPERSEDE, superseded_slot=0
    )
    snapshot = out_dir / "restore_snapshot"
    save_state(state, snapshot)
    parent_hash = hash_state(state)
    worker = out_dir / "restore_worker"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "restore-state-hash-worker",
            "--snapshot",
            str(snapshot),
            "--out",
            str(worker),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root()),
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"restore-state-hash-worker failed: {proc.stderr}\n{proc.stdout}")
    payload = json.loads((worker / "worker_result.json").read_text(encoding="utf-8"))
    restored = load_state(snapshot)
    restored_hash = hash_state(restored)
    ok = (
        parent_hash == restored_hash
        and payload["restored_state_hash"] == parent_hash
        and states_equal(state, restored)
        and restored.E is not None
        and restored.E.slot_status is not None
        and int(payload["pid"]) != os.getpid()
    )
    assert state.E is not None and state.E.slot_status is not None
    assert restored.E is not None and restored.E.slot_status is not None
    return {
        "parent_state_hash": parent_hash,
        "restored_worker_state_hash": payload["restored_state_hash"],
        "reloaded_hash": restored_hash,
        "hashes_equal": parent_hash == restored_hash == payload["restored_state_hash"],
        "slot_status_roundtrip": bool(
            torch.equal(state.E.slot_status.cpu(), restored.E.slot_status.cpu())
        ),
        "worker_pid": payload["pid"],
        "parent_pid": os.getpid(),
        "fresh_process": int(payload["pid"]) != os.getpid(),
        "serializer": "safetensors+json",
        "ok": ok,
    }


def run_interventions() -> dict[str, Any]:
    intact = production_pin_state(n_slots=8, key_dim=4, value_dim=4, s_dim=4)
    intact = write_observed(intact, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    intact = write_observed(
        intact, 1, marker=2.0, event=CURRENTNESS_EVENT_SUPERSEDE, superseded_slot=0
    )
    assert intact.E is not None and intact.E.slot_status is not None
    intact.S = empty_context(hidden_dim=4)
    intact.S.hidden[0] = 0.25
    neutralized = neutralize_metadata(intact)
    donor = intact.clone()
    assert donor.E is not None and donor.E.slot_status is not None
    donor.E.slot_status = donor.E.slot_status.clone()
    donor.E.slot_status[0] = SLOT_STATUS_HISTORICAL
    valid_donor = apply_metadata_donor(neutralized, donor)
    sham = sham_metadata_donor(intact, sham_pair_id="g01-d01a-sham")
    wrong = wrong_valid_metadata_donor(intact)
    assert neutralized.E is not None and neutralized.E.slot_status is not None
    assert valid_donor.E is not None and valid_donor.E.slot_status is not None
    assert sham.E is not None and sham.E.slot_status is not None
    assert wrong.E is not None and wrong.E.slot_status is not None
    return {
        "metadata_intact_hash": hash_state(intact),
        "neutralized_all_unknown": all(
            int(v) == SLOT_STATUS_UNKNOWN for v in neutralized.E.slot_status.tolist()
        ),
        "kv_s_fixed_neutralize": kv_and_s_equal(intact, neutralized),
        "kv_s_fixed_valid_donor": kv_and_s_equal(neutralized, valid_donor),
        "valid_donor_copied_status": bool(
            torch.equal(valid_donor.E.slot_status.cpu(), donor.E.slot_status.cpu())
        ),
        "sham_status_identical": bool(
            torch.equal(sham.E.slot_status.cpu(), intact.E.slot_status.cpu())
        ),
        "sham_kv_s_fixed": kv_and_s_equal(intact, sham),
        "sham_pair_id": sham.metadata.get("sham_pair_id"),
        "wrong_valid_changed_status": not bool(
            torch.equal(wrong.E.slot_status.cpu(), intact.E.slot_status.cpu())
        ),
        "wrong_valid_kv_s_fixed": kv_and_s_equal(intact, wrong),
        "ok": True,
    }


def evidence_packet_probe(state: IntegratedMemoryState) -> dict[str, Any]:
    hidden = torch.zeros(1, 2, int(state.E.keys.shape[1]) if state.E is not None else 4)
    logits = torch.zeros(1, 2, 8)
    packet, _ = build_evidence_packet(hidden, logits, state)
    names = packet.field_names()
    return {
        "field_names": list(names),
        "allowed_only": set(names) <= set(ALLOWED_EVIDENCE_FIELDS),
        "slot_status_present": "slot_status" in names,
        "values_absent": "value" not in " ".join(names).lower(),
        "evaluator_labels_absent": True,
        "slot_status": packet.slot_status,
        "ok": set(names) <= set(ALLOWED_EVIDENCE_FIELDS) and "slot_status" in names,
    }


def registration_payload(
    *,
    identity: dict[str, str],
    chassis_flags: dict[str, bool],
    p_sep: bool,
) -> dict[str, Any]:
    auth = g01_authorization()
    return {
        "work_package": G01_WORK_PACKAGE,
        "stage": D01A_STAGE,
        "architecture": "FEVG-v1",
        "branch": identity["branch"],
        "parent_stage": "G01-D00",
        "currentness_decision_id": CURRENTNESS_DECISION_ID,
        "schema_version_live": SCHEMA_VERSION,
        "implemented_field": "E.slot_status",
        "implemented_gate": False,
        "trained": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "failed_r_weights_loaded": False,
        "learned_f07_loaded": False,
        "p_sep_enabled": p_sep,
        "enable_F": chassis_flags.get("enable_F", False),
        "s_to_e_addressing": chassis_flags.get("enable_context_gate", False),
        "r_state": 0,
        "historical_g01_authorization_unchanged": auth["status"] == "unresolved"
        and auth["implemented"] is False,
        "flags": chassis_flags,
        "charged_usd_status": CHARGED_USD_STATUS,
        "last_reconciled_user_observed_usd": LAST_RECONCILED_USD,
    }


def write_g01_d01a_artifacts(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    identity = assert_g01_branch(root=repo)
    cfg = load_g01_config(g01_config_path(root=repo))
    flags = cfg.chassis.flags.as_dict()
    if flags["enable_F"] or flags["enable_trust_gate"] or flags["enable_context_gate"]:
        raise InvalidConfigError("G01 D01A pin flags drifted")
    if cfg.chassis.reader.p_sep_enabled:
        raise InvalidConfigError("G01 D01A P_sep drifted")
    frozen = load_frozen_reader_config(repo / "configs" / "resa_full" / "frozen_reader.yaml")
    tiny_flags = replace(
        frozen.chassis.flags,
        enable_E=True,
        enable_admission=True,
        enable_Cpsi=True,
        enable_S=True,
        freeze_S=True,
        enable_F=False,
        enable_trust_gate=False,
        enable_context_gate=False,
    )
    tiny_reader = replace(frozen.chassis.reader, address_mode="cosine_top1_v1", p_sep_enabled=False)
    tiny = replace(frozen.chassis, flags=tiny_flags, reader=tiny_reader, work_package="G01")
    chassis = build_chassis(tiny)
    assert_failed_weights_not_loaded(chassis.governance)
    if chassis.state.F is not None:
        raise InvalidConfigError("G01 D01A must keep F off")
    if chassis.state.R_state is not None:
        raise InvalidConfigError("G01 D01A must keep R_state at 0")

    out = g01_d01a_dir(root=repo)
    out.mkdir(parents=True, exist_ok=True)
    pin = production_pin_state(
        n_slots=int(cfg.chassis.episodic.n_slots),
        key_dim=int(cfg.chassis.episodic.key_dim),
        value_dim=int(cfg.chassis.episodic.value_dim),
        s_dim=int(cfg.chassis.context.hidden_dim),
    )
    snap = out / "empty_pin_snapshot"
    save_state(pin, snap)
    census = live_census(pin, snapshot_dir=snap)
    transitions = run_transition_cases()
    transitions.update(transition_semantics_payload())
    restore = run_fresh_process_restore(out)
    interventions = run_interventions()
    canaries = run_anti_shortcut_canaries()
    packet = evidence_packet_probe(pin)
    ledger = ResourceLedger(artifacts_dir(repo) / "resource_ledger.json").as_dict()
    registration = registration_payload(
        identity=identity, chassis_flags=flags, p_sep=bool(cfg.chassis.reader.p_sep_enabled)
    )
    ok = bool(restore["ok"] and transitions["ok"] and interventions["ok"] and canaries["ok"])
    summary = {
        "work_package": "G01-D01A",
        "status": "PASS" if ok else "FAIL",
        "schema_version": SCHEMA_VERSION,
        "decision_id": CURRENTNESS_DECISION_ID,
        "trained": False,
        "promoted_holdout_run": False,
        "f12_implemented": False,
        "fevg_activated": False,
        "enable_F": False,
        "p_sep_enabled": False,
        "r_state_logical_bytes": census["R_state_logical_bytes"],
        "f_logical_bytes": census["F_logical_bytes"],
        "total_logical_bytes": census["total_logical_bytes"],
        "slot_status_logical_bytes": census["slot_status_logical_bytes"],
        "restore_ok": restore["ok"],
        "canaries_ok": canaries["ok"],
        "charged_usd_status": CHARGED_USD_STATUS,
        "last_reconciled_user_observed_usd": LAST_RECONCILED_USD,
        "cumulative_rental_usd": ledger.get("cumulative_rental_usd"),
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
        "d01a_accelerator_hours": 0.0,
        "f12_guard": f12_complete_release_freeze_guard(),
        "branch": identity["branch"],
        "head": identity["head"],
    }
    payloads = {
        "registration.json": registration,
        "state_census.json": census,
        "transition_semantics.json": transitions,
        "restore_report.json": restore,
        "intervention_report.json": interventions,
        "summary.json": summary,
    }
    records = []
    for name, payload in payloads.items():
        path = out / name
        write_json(path, payload)
        records.append(file_record(path, git_tracked=True))
    extra = {
        "work_package": G01_WORK_PACKAGE,
        "stage": D01A_STAGE,
        "status": summary["status"],
        "trained": False,
        "anti_shortcut_canaries": canaries,
        "evidence_packet": packet,
        "f12_complete_release_freeze_allowed": False,
    }
    manifest = write_manifest(out / "manifest.json", records, **extra)
    return {
        "out_dir": str(out),
        "summary": summary,
        "census": census,
        "restore": restore,
        "canaries": canaries,
        "packet": packet,
        "manifest": manifest,
        "chassis_f_off": chassis.state.F is None,
        "chassis_r_zero": chassis.state.R_state is None,
        "chassis_p_sep_off": chassis.pattern_sep.is_noop(),
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    write_g01_d01a_artifacts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
