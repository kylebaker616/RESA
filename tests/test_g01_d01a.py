from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import load_frozen_reader_config, load_g01_config
from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.g01_d00 import assert_failed_weights_not_loaded, g01_config_path
from pom_resa_full.g01_d01a import (
    evidence_packet_probe,
    live_census,
    production_pin_state,
    run_anti_shortcut_canaries,
    run_fresh_process_restore,
    run_interventions,
    run_transition_cases,
    write_g01_d01a_artifacts,
    write_observed,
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
    CURRENTNESS_EVENT_ORDINARY,
    CURRENTNESS_EVENT_PRESENT_STATE,
    CURRENTNESS_EVENT_SUPERSEDE,
)
from pom_resa_full.memory.evidence import ALLOWED_EVIDENCE_FIELDS, FORBIDDEN_EVIDENCE_FIELDS
from pom_resa_full.memory.governance import AlwaysUseEGovernance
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
    EpisodicState,
    IntegratedMemoryState,
    empty_episodic,
)
from pom_resa_full.state.serializer import load_state, save_state


def _tiny_g01_like():
    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    flags = replace(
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
    reader = replace(frozen.chassis.reader, address_mode="cosine_top1_v1", p_sep_enabled=False)
    return replace(frozen.chassis, flags=flags, reader=reader, work_package="G01")


def test_schema_version_update() -> None:
    assert SCHEMA_VERSION == "0.2"
    state = production_pin_state()
    assert state.schema_version == "0.2"
    assert state.E is not None
    assert state.E.slot_status is not None


def test_exact_slot_status_dtype_shape() -> None:
    state = production_pin_state()
    assert state.E is not None and state.E.slot_status is not None
    assert state.E.slot_status.dtype == torch.int32
    assert tuple(state.E.slot_status.shape) == (32,)
    assert int(state.E.slot_status.min().item()) == SLOT_STATUS_UNKNOWN


def test_exact_logical_byte_census() -> None:
    state = production_pin_state()
    census = census_state(state)
    assert state.E is not None and state.E.slot_status is not None
    assert logical_bytes(state.E.slot_status) == 128
    assert census.logical_bytes_by_class["E"] == 262528
    assert census.logical_bytes_by_class["S"] == 128
    assert census.logical_bytes_by_class["F"] == 0
    assert census.logical_bytes_by_class["R_state"] == 0
    assert census.total_logical_bytes == 262656
    assert live_census(state)["total_logical_bytes"] == 262656


def test_initialization_write_supersession_and_eviction() -> None:
    cases = run_transition_cases()
    for key in (
        "empty_slot",
        "fresh_ordinary_write",
        "unrelated_write",
        "revision_overwrite",
        "explicit_supersession",
        "historical_preservation",
        "slot_eviction_replacement",
        "hard_reset",
    ):
        assert cases[key]["ok"], key
    assert cases["ok"]
    encoding = cases["encoding"]["codes"]
    assert encoding == {
        "0": "UNKNOWN",
        "1": "CURRENT",
        "2": "HISTORICAL",
        "3": "SUPERSEDED",
    }


def test_unrelated_write_locality_and_supersession() -> None:
    state = production_pin_state(n_slots=4, key_dim=4, value_dim=4, s_dim=4)
    state = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    assert state.E is not None and state.E.slot_status is not None
    before = int(state.E.slot_status[0].item())
    state = write_observed(state, 1, marker=2.0, event=CURRENTNESS_EVENT_ORDINARY)
    assert int(state.E.slot_status[0].item()) == before == SLOT_STATUS_CURRENT
    assert int(state.E.slot_status[1].item()) == SLOT_STATUS_UNKNOWN
    state = write_observed(
        state, 2, marker=3.0, event=CURRENTNESS_EVENT_SUPERSEDE, superseded_slot=0
    )
    assert int(state.E.slot_status[0].item()) == SLOT_STATUS_SUPERSEDED
    assert int(state.E.slot_status[2].item()) == SLOT_STATUS_CURRENT
    assert float(state.E.occupancy[0].item()) == 1.0


def test_eviction_replacement_semantics() -> None:
    state = production_pin_state(n_slots=4, key_dim=4, value_dim=4, s_dim=4)
    state = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    evicted = evict_slot(state, 0)
    assert evicted.E is not None and evicted.E.slot_status is not None
    assert int(evicted.E.slot_status[0].item()) == SLOT_STATUS_UNKNOWN
    replaced = write_observed(evicted, 0, marker=9.0, event=CURRENTNESS_EVENT_ORDINARY)
    assert replaced.E is not None and replaced.E.slot_status is not None
    assert int(replaced.E.slot_status[0].item()) == SLOT_STATUS_UNKNOWN


def test_high_strength_stale_and_low_strength_current_controls() -> None:
    canaries = run_anti_shortcut_canaries()
    assert canaries["ok"]
    assert canaries["A_high_strength_superseded_remains_superseded"]
    assert canaries["B_low_strength_current_remains_current"]
    assert canaries["C_unrelated_write_does_not_change_target"]
    assert canaries["D_historical_item_available_in_separate_slot"]
    assert canaries["E_eviction_does_not_leave_invalid_metadata"]


def test_deterministic_serialization_and_hash_includes_slot_status(tmp_path: Path) -> None:
    state = production_pin_state(n_slots=4, key_dim=4, value_dim=4, s_dim=4)
    state = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    save_state(state, tmp_path / "a")
    restored = load_state(tmp_path / "a")
    assert restored.schema_version == "0.2"
    assert hash_state(state) == hash_state(restored)
    other = state.clone()
    assert other.E is not None and other.E.slot_status is not None
    other.E.slot_status = other.E.slot_status.clone()
    other.E.slot_status[0] = SLOT_STATUS_SUPERSEDED
    assert hash_state(other) != hash_state(state)
    assert kv_and_s_equal(state, other)


def test_fresh_process_exact_restore(tmp_path: Path) -> None:
    report = run_fresh_process_restore(tmp_path)
    assert report["ok"]
    assert report["hashes_equal"]
    assert report["slot_status_roundtrip"]
    assert report["fresh_process"]


def test_metadata_donor_and_matched_sham() -> None:
    report = run_interventions()
    assert report["ok"]
    assert report["neutralized_all_unknown"]
    assert report["kv_s_fixed_neutralize"]
    assert report["valid_donor_copied_status"]
    assert report["sham_status_identical"]
    assert report["wrong_valid_changed_status"]
    intact = production_pin_state(n_slots=4, key_dim=4, value_dim=4, s_dim=4)
    intact = write_observed(intact, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    neutralized = neutralize_metadata(intact)
    sham = sham_metadata_donor(intact, sham_pair_id="unit")
    donor = intact.clone()
    assert donor.E is not None and donor.E.slot_status is not None
    donor.E.slot_status = donor.E.slot_status.clone()
    donor.E.slot_status[0] = SLOT_STATUS_HISTORICAL
    applied = apply_metadata_donor(neutralized, donor)
    wrong = wrong_valid_metadata_donor(intact)
    assert kv_and_s_equal(intact, neutralized)
    assert kv_and_s_equal(intact, sham)
    assert kv_and_s_equal(neutralized, applied)
    assert kv_and_s_equal(intact, wrong)


def test_evidence_packet_exposes_approved_metadata_only() -> None:
    state = production_pin_state(n_slots=4, key_dim=4, value_dim=4, s_dim=4)
    state = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    payload = evidence_packet_probe(state)
    assert payload["ok"]
    for name in payload["field_names"]:
        assert name in ALLOWED_EVIDENCE_FIELDS
        assert name not in FORBIDDEN_EVIDENCE_FIELDS


def test_r_state_f_and_p_sep_remain_off() -> None:
    chassis = build_chassis(_tiny_g01_like())
    assert chassis.state.R_state is None
    assert chassis.state.F is None
    assert chassis.pattern_sep.is_noop()
    assert isinstance(chassis.governance, AlwaysUseEGovernance)
    assert_failed_weights_not_loaded(chassis.governance)
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.reader.p_sep_enabled is False
    census = census_state(production_pin_state())
    assert census.logical_bytes_by_class["F"] == 0
    assert census.logical_bytes_by_class["R_state"] == 0


def test_f12_guard_remains_blocked() -> None:
    auth = g01_authorization()
    assert auth["implemented"] is False
    assert f12_complete_release_freeze_allowed() is False
    assert not (repo_root() / "docs" / "progress" / "resa_full" / "p_f12_report.md").is_file()


def test_legacy_schema_01_checkpoint_hash_unchanged() -> None:
    ckpt = artifacts_dir() / "checkpoints" / "F06_fallback_E_Cpsi_S_v1" / "canonical_state"
    meta = json.loads(
        (artifacts_dir() / "checkpoints" / "F06_fallback_E_Cpsi_S_v1" / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    state = load_state(ckpt)
    assert state.schema_version == "0.1"
    assert state.E is not None
    assert state.E.slot_status is None
    assert hash_state(state) == meta["canonical_state_hash"]
    assert "E.slot_status" not in state.tensor_map()


def test_write_g01_d01a_artifacts() -> None:
    from pom_resa_full.g01_d00 import git_identity
    from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, FEASIBILITY_BRANCH

    if git_identity()["branch"] in {FEASIBILITY_BRANCH, ADOPTED_8B_BRANCH}:
        pytest.skip("G01 writers stay off the isolated 8B G01 branches")
    summary = write_g01_d01a_artifacts()
    out = Path(summary["out_dir"])
    for name in (
        "registration.json",
        "state_census.json",
        "transition_semantics.json",
        "restore_report.json",
        "intervention_report.json",
        "summary.json",
        "manifest.json",
    ):
        path = out / name
        assert path.is_file()
        json.loads(path.read_text(encoding="utf-8"))
    census = json.loads((out / "state_census.json").read_text(encoding="utf-8"))
    assert census["schema_version"] == "0.2"
    assert census["total_logical_bytes"] == 262656
    restore = json.loads((out / "restore_report.json").read_text(encoding="utf-8"))
    assert restore["ok"] is True
    registration = json.loads((out / "registration.json").read_text(encoding="utf-8"))
    assert registration["trained"] is False
    assert registration["f12_implemented"] is False


def test_unregistered_slot_status_code_rejected() -> None:
    e = empty_episodic(n_slots=2, key_dim=2, value_dim=2)
    assert e.slot_status is not None
    bad = e.slot_status.clone()
    bad[0] = 7
    with pytest.raises(CanonicalStateError, match="unregistered"):
        IntegratedMemoryState(
            E=EpisodicState(
                keys=e.keys,
                values=e.values,
                occupancy=e.occupancy,
                strength=e.strength,
                slot_status=bad,
            )
        )


def test_apply_slot_writes_does_not_touch_unrelated_status() -> None:
    state = production_pin_state(n_slots=4, key_dim=4, value_dim=4, s_dim=4)
    state = write_observed(state, 0, marker=1.0, event=CURRENTNESS_EVENT_PRESENT_STATE)
    assert state.E is not None
    after = apply_slot_writes(
        state,
        keys=torch.full_like(state.E.keys[1], 2.0),
        values=torch.full_like(state.E.values[1], 2.5),
        slots=(1,),
        touched={1},
        currentness_event=CURRENTNESS_EVENT_ORDINARY,
    )
    assert after.E is not None and after.E.slot_status is not None
    assert int(after.E.slot_status[0].item()) == SLOT_STATUS_CURRENT
    assert int(after.E.slot_status[1].item()) == SLOT_STATUS_UNKNOWN
