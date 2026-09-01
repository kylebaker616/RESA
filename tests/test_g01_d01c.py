from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import load_frozen_reader_config, load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import (
    D01C_MAX_OFFSET,
    D01C_TOTAL_PER_FAMILY,
    D01C_TRAIN_PER_FAMILY,
    D01C_VAL_PER_FAMILY,
    FAMILY_HISTORICAL,
    FAMILY_STALE,
    G01_DEV_OFFSET,
    G01_PROMOTED_OFFSET,
    assert_d01c_dev_only,
    assert_d01c_split_fits_dev_namespace,
    canonical_anti_shortcut_specs,
    d01c_family_seed_offset,
    d01c_split_for_index,
    iter_g01_dev_episodes,
)
from pom_resa_full.g01_d00 import g01_config_path, qualification_gates
from pom_resa_full.g01_d01b import assert_g01_d01b_carriers
from pom_resa_full.g01_d01c import (
    ACCOUNTING_RECONCILIATION_USD,
    D01B_ACCELERATOR_HOURS,
    D01B_IMPLEMENTATION_COMMIT,
    D01B_PINNED_HASHES,
    D01B_REPORT_COMMIT,
    HISTORICAL_QUERY_UTILITY_MIN,
    USER_OBSERVED_CUMULATIVE_USD,
    V11_DECISION_ID,
    allocated_v11_decision_id,
    assert_d01b_negative_preserved,
    assert_d01c_promoted_guard,
    d01c_qualification_gates,
    g01_d01c_dir,
)
from pom_resa_full.g01_d01f1_external_review import (
    USER_OBSERVED_CUMULATIVE_USD as LIVE_USER_OBSERVED_CUMULATIVE_USD,
)
from pom_resa_full.memory.admission import LearnedAdmission
from pom_resa_full.memory.evidence import FORBIDDEN_EVIDENCE_FIELDS, build_evidence_packet
from pom_resa_full.memory.fevg_v1_1_design import (
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
    assert_structural_currentness_marks,
    assert_value_summary_does_not_enter_packet,
    currentness_relation,
    currentness_veto_v1_1,
    detached_value_summary,
    historical_is_globally_none,
    selected_value_from_state,
    static_value_projection,
)
from pom_resa_full.memory.governance import AlwaysUseEGovernance
from pom_resa_full.memory.retention import LearnedRetention
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_SUPERSEDED,
    SLOT_STATUS_UNKNOWN,
    empty_episodic,
    empty_state,
)
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import HARD_STOP_USD, ResourceLedger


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


def test_promoted_namespace_61000_remains_inaccessible() -> None:
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01c_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01c_dev_only(offset=G01_PROMOTED_OFFSET)
    with pytest.raises(InvalidConfigError, match="promoted"):
        d01c_family_seed_offset("ordinary_useful", 0, promoted=True)
    assert D01C_MAX_OFFSET < G01_PROMOTED_OFFSET
    offset = d01c_family_seed_offset("ordinary_useful", D01C_TOTAL_PER_FAMILY - 1)
    assert G01_DEV_OFFSET <= offset < G01_PROMOTED_OFFSET
    assert_d01c_split_fits_dev_namespace()
    d01b = iter_g01_dev_episodes()
    assert_d01c_promoted_guard(d01b)


def test_historical_fevg_v1_artifacts_unchanged() -> None:
    preserved = assert_d01b_negative_preserved()
    assert preserved["selected"]["selected"] is False
    d01b = artifacts_dir() / "G01_D01B"
    for name, expected in D01B_PINNED_HASHES.items():
        assert sha256_file(d01b / name) == expected
    assert D01B_IMPLEMENTATION_COMMIT == "2730f8df71c7f068789df9499b4783dd6417e4ec"
    assert D01B_REPORT_COMMIT == "6f2df5dc5d0e514b2699a2a1759343f3816eda31"


def test_billing_reconciliation_and_pending_d01b() -> None:
    recon = json.loads((g01_d01c_dir() / "accounting_reconciliation.json").read_text())
    assert recon["entry_kind"] == "accounting_reconciliation"
    assert recon["accelerator_hours"] == 0
    assert recon["charged_usd"] == ACCOUNTING_RECONCILIATION_USD
    assert recon["user_observed_cumulative_rental_usd"] == USER_OBSERVED_CUMULATIVE_USD
    assert recon["remaining_to_hard_stop_usd"] == pytest.approx(165.78)
    assert recon["d01b_charged_usd_status"] == "pending_user_observed_billing"
    assert recon["d01b_scientific_accelerator_hours"] == D01B_ACCELERATOR_HOURS
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(LIVE_USER_OBSERVED_CUMULATIVE_USD)
    assert ledger["remaining_to_hard_stop_usd"] == pytest.approx(
        HARD_STOP_USD - LIVE_USER_OBSERVED_CUMULATIVE_USD
    )
    recon_entries = [
        e
        for e in ledger["entries"]
        if e.get("entry_kind") == "accounting_reconciliation"
        and abs(float(e.get("charged_usd", 0.0)) - ACCOUNTING_RECONCILIATION_USD) < 1.0e-9
    ]
    assert len(recon_entries) == 1
    assert recon_entries[0]["accelerator_hours"] == 0.0
    d01b = next(
        e for e in ledger["entries"] if str(e.get("description", "")).startswith("G01-D01B")
    )
    assert d01b["charged_usd_status"] == "pending_user_observed_billing"
    assert d01b["charged_usd"] == 0.0


def test_temporal_applicability_is_query_conditioned() -> None:
    assert currentness_veto_v1_1(SLOT_STATUS_SUPERSEDED, INTENT_CURRENT) is True
    assert currentness_veto_v1_1(SLOT_STATUS_HISTORICAL, INTENT_CURRENT) is True
    assert currentness_veto_v1_1(SLOT_STATUS_SUPERSEDED, INTENT_HISTORICAL) is False
    assert currentness_relation(SLOT_STATUS_SUPERSEDED, INTENT_HISTORICAL) == "potentially_eligible"
    assert currentness_relation(SLOT_STATUS_HISTORICAL, INTENT_HISTORICAL) == "eligible"
    assert currentness_relation(SLOT_STATUS_CURRENT, INTENT_HISTORICAL) == (
        "do_not_assume_historical_correctness"
    )
    assert currentness_veto_v1_1(SLOT_STATUS_UNKNOWN, INTENT_CURRENT) is False
    assert currentness_relation(SLOT_STATUS_SUPERSEDED, INTENT_UNSPECIFIED) == "conservative_null"
    assert historical_is_globally_none() is False
    assert currentness_relation(SLOT_STATUS_HISTORICAL, INTENT_HISTORICAL) != "veto"


def test_strength_marks_remain_structural() -> None:
    specs = canonical_anti_shortcut_specs(promoted=False)
    stale = next(s for s in specs if "high_strength_stale" in s.anti_shortcut_tags)
    current = next(s for s in specs if "low_strength_current" in s.anti_shortcut_tags)
    assert stale.family == FAMILY_STALE
    assert stale.high_strength is True
    assert stale.slot_status == "SUPERSEDED"
    assert current.slot_status == "CURRENT"
    assert current.high_strength is False
    assert_structural_currentness_marks(
        high_strength_superseded=(4000.0, SLOT_STATUS_SUPERSEDED),
        low_strength_current=(0.1, SLOT_STATUS_CURRENT),
    )


def test_feature_sufficiency_audit_uses_dev_only() -> None:
    split = json.loads((g01_d01c_dir() / "dev_split_manifest.json").read_text())
    assert split["promoted_namespace_untouched"] is True
    assert split["generated_promoted_examples"] is False
    assert split["below_61000"] is True
    assert split["max_offset"] < G01_PROMOTED_OFFSET
    assert split["train_per_family"] == D01C_TRAIN_PER_FAMILY
    assert split["val_per_family"] == D01C_VAL_PER_FAMILY
    assert d01c_split_for_index(0) == "train"
    assert d01c_split_for_index(63) == "train"
    assert d01c_split_for_index(64) == "val"
    assert d01c_split_for_index(95) == "val"
    summary = json.loads((g01_d01c_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["promoted_holdout_inspected"] is False
    assert summary["trained_fevg_v1_1"] is False


def test_value_summary_cannot_inject_into_decoder_or_packet() -> None:
    state = empty_state(work_package="G01")
    state.E = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    assert state.E is not None
    key = torch.zeros(8)
    key[0] = 1.0
    state.E.keys[0] = key
    state.E.occupancy[0] = 1.0
    state.E.values[0] = torch.full((8,), 9.0)
    hidden = torch.zeros(1, 2, 8)
    hidden[0, -1] = key
    logits = torch.zeros(1, 2, 16)
    before = hidden.clone()
    packet, _ = build_evidence_packet(hidden, logits, state)
    assert_value_summary_does_not_enter_packet(packet)
    value = selected_value_from_state(state, packet.selected_slot)
    assert value is not None
    proj = static_value_projection(8)
    summary = detached_value_summary(value, proj)
    assert summary.numel() == 8
    packet2, _ = build_evidence_packet(hidden, logits, state)
    assert torch.equal(before, hidden)
    assert "value" not in packet2.field_names()
    assert "v_summary" not in packet2.field_names()
    for name in (
        "expected_answer",
        "evaluation_condition_label",
        "promoted_correctness_label",
        "fixture_id",
    ):
        assert name in FORBIDDEN_EVIDENCE_FIELDS
        assert name not in packet2.field_names()


def test_r_state_f_and_f12_remain_off() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.reader.p_sep_enabled is False
    chassis = build_chassis(_tiny_g01_like())
    assert isinstance(chassis.governance, AlwaysUseEGovernance)
    assert not isinstance(chassis.admission, LearnedAdmission)
    assert not isinstance(chassis.retention, LearnedRetention)
    assert chassis.state.R_state is None
    assert_g01_d01b_carriers(chassis)
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01c_dir() / "summary.json").read_text())
    assert summary["r_state"] == 0
    assert summary["enable_F"] is False
    assert summary["f12_implemented"] is False
    assert summary["p_sep_enabled"] is False
    assert summary["s_to_e_addressing"] is False
    assert summary["failed_f06_activated"] is False
    assert summary["failed_f09_activated_as_g01_policy"] is False
    assert summary["learned_f07_activated"] is False


def test_q01_gates_unchanged_and_historical_gate_frozen() -> None:
    original = qualification_gates()["gates"]
    d01c = d01c_qualification_gates()
    for key, value in original.items():
        assert d01c["gates"][key] == value
    assert d01c["historical_query_utility_min"] == HISTORICAL_QUERY_UTILITY_MIN == 0.75
    assert d01c["q01_minima_unchanged"] is True
    artifact = json.loads((g01_d01c_dir() / "qualification_gates.json").read_text())
    assert artifact["gates"]["ordinary_utility_min"] == 0.75
    assert artifact["gates"]["historical_query_utility_min"] == 0.75
    assert allocated_v11_decision_id() == V11_DECISION_ID
    arch = json.loads((g01_d01c_dir() / "fevg_v1_1_architecture.json").read_text())
    assert arch["architecture"] == "FEVG-v1.1"
    assert arch["trained_in_d01c"] is False
    assert arch["promoted_61000_untouched"] is True
    assert arch["d01b_informed"] is True
    assert arch["factors"]["relevance"]["retain_failed_neural_head"] is False
    _ = FAMILY_HISTORICAL
