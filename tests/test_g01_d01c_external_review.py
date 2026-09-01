from __future__ import annotations

import csv
import json
from inspect import signature

import pytest
import torch

from pom_resa_full.backbone.read_interfaces import select_candidate_without_values
from pom_resa_full.config import load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import (
    CURRENT_INTENT_MARKERS,
    G01_DEV_OFFSET,
    G01_PROMOTED_OFFSET,
    HISTORICAL_INTENT_MARKERS,
    assert_d01c_dev_only,
)
from pom_resa_full.g01_d00 import g01_config_path
from pom_resa_full.g01_d01b import _form_s, prepare_episode
from pom_resa_full.g01_d01c import (
    D01B_IMPLEMENTATION_COMMIT,
    D01B_REPORT_COMMIT,
    g01_d01c_dir,
)
from pom_resa_full.g01_d01c_external_review import (
    D01C_IMPL_COMMIT,
    D01C_PINNED_HASHES,
    D01C_REPORT_COMMIT,
    DUAL_SLOT_OFFSET_START,
    FORBIDDEN_S_FEATURE_INPUTS,
    FORBIDDEN_TEMPORAL_INTENT_INPUTS,
    PROSPECTIVE_BUFFER_START,
    S_HIDDEN_DEV_CONTEXT_AUROC,
    assert_d01c_artifacts_unchanged,
    assert_promoted_61000_untouched,
    compute_query_temporal_intent,
    d01c_template_split_audit,
    g01_d01c_review_dir,
    hidden_temporal_intent_signature,
    prospective_template_split_plan,
    s_claim_status_payload,
    s_governance_feature_vector,
    temporal_intent_from_query_tokens,
)
from pom_resa_full.g01_d01f1_external_review import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.memory.fevg_v1_1_design import (
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
    temporal_intent_from_query_hidden,
)
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_SUPERSEDED,
    empty_episodic,
)
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


def test_d01c_artifacts_unchanged() -> None:
    observed = assert_d01c_artifacts_unchanged()
    d01c = g01_d01c_dir()
    for name, expected in D01C_PINNED_HASHES.items():
        assert sha256_file(d01c / name) == expected
        assert observed[name] == expected
    assert D01C_IMPL_COMMIT == "9232f5593ab3f1a2979e2e9326e6f3fb9d395744"
    assert D01C_REPORT_COMMIT == "738b308d6b114d1801082ef20e9d490567362baa"
    assert D01B_IMPLEMENTATION_COMMIT == "2730f8df71c7f068789df9499b4783dd6417e4ec"
    assert D01B_REPORT_COMMIT == "6f2df5dc5d0e514b2699a2a1759343f3816eda31"


def test_promoted_61000_untouched() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01c_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01c_dev_only(offset=G01_PROMOTED_OFFSET)
    assert PROSPECTIVE_BUFFER_START < G01_PROMOTED_OFFSET
    assert DUAL_SLOT_OFFSET_START < G01_PROMOTED_OFFSET
    assert G01_DEV_OFFSET <= PROSPECTIVE_BUFFER_START
    summary = json.loads((g01_d01c_review_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["promoted_holdout_inspected"] is False
    assert summary["trained_fevg_v1_1"] is False


def test_s_governance_causal_claim_remains_false() -> None:
    claim = s_claim_status_payload()
    assert claim["S_hidden_DEV_context_AUROC"] == pytest.approx(S_HIDDEN_DEV_CONTEXT_AUROC)
    assert claim["S_DEV_context_feature_supported"] is True
    assert claim["S_selected_for_FEVG_v1_1_context_factor"] is True
    assert claim["S_causal_governance_contribution_earned"] is False
    assert claim["do_not_call_s_earned_for_governance"] is True
    artifact = json.loads((g01_d01c_review_dir() / "s_claim_status.json").read_text())
    assert artifact["S_causal_governance_contribution_earned"] is False
    summary = json.loads((g01_d01c_review_dir() / "summary.json").read_text())
    assert summary["s_causal_governance_contribution_earned"] is False


def test_temporal_intent_cannot_consume_fixture_evaluator_labels() -> None:
    sig = hidden_temporal_intent_signature()
    assert sig["consumes_fixture_or_evaluator_labels"] is False
    names = set(signature(temporal_intent_from_query_hidden).parameters)
    assert names.isdisjoint(FORBIDDEN_TEMPORAL_INTENT_INPUTS)
    token_names = set(signature(temporal_intent_from_query_tokens).parameters)
    assert token_names == {"query_token_ids"}
    with pytest.raises(TypeError):
        temporal_intent_from_query_hidden(torch.zeros(8), family="historical_query")  # type: ignore[call-arg]
    with pytest.raises(InvalidConfigError, match="forbidden"):
        compute_query_temporal_intent((18_000,), family="historical_query")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        compute_query_temporal_intent((18_000,), expected_answer=7)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        compute_query_temporal_intent((18_000,), query_kind="historical")
    assert compute_query_temporal_intent((18_000,)) == INTENT_UNSPECIFIED
    assert compute_query_temporal_intent((CURRENT_INTENT_MARKERS[0], 18_000)) == INTENT_CURRENT
    assert (
        compute_query_temporal_intent((HISTORICAL_INTENT_MARKERS[0], 18_000)) == INTENT_HISTORICAL
    )
    assert temporal_intent_from_query_hidden(torch.zeros(8)) == INTENT_UNSPECIFIED
    provenance = json.loads((g01_d01c_review_dir() / "temporal_intent_provenance.json").read_text())
    assert provenance["d01c_paraphrase_marker_injection"]["uses_fixture_family"] is True
    assert provenance["prospective_redesign"]["failure_default"] == INTENT_UNSPECIFIED
    assert provenance["prospective_redesign"]["trained_in_this_run"] is False


def test_s_governance_features_cannot_consume_target_labels() -> None:
    names = set(signature(s_governance_feature_vector).parameters)
    assert "s_hidden" in names
    assert names.isdisjoint(FORBIDDEN_S_FEATURE_INPUTS - {"kwargs"})
    hidden = torch.ones(32)
    out = s_governance_feature_vector(hidden)
    assert torch.equal(out, hidden.float().reshape(-1))
    with pytest.raises(InvalidConfigError, match="forbidden"):
        s_governance_feature_vector(hidden, context_valid=True)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        s_governance_feature_vector(hidden, family="context_invalid")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        s_governance_feature_vector(hidden, target_action="NONE")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        s_governance_feature_vector(hidden, expected_answer=3)
    form_names = set(signature(_form_s).parameters)
    prep_names = set(signature(prepare_episode).parameters)
    assert form_names.isdisjoint({"context_valid", "family", "target_action"})
    assert "tokens" in form_names
    assert prep_names.isdisjoint({"context_valid_label", "evaluator_target"})
    provenance = json.loads((g01_d01c_review_dir() / "s_feature_provenance.json").read_text())
    assert provenance["direct_target_label_leakage"] is False
    assert provenance["direct_initialization_from_context_valid_label"] is False
    assert provenance["promoted_data_used"] is False


def test_template_split_audit_reports_overlap() -> None:
    audit = d01c_template_split_audit()
    assert audit["structural_template_overlap_count"] == 8
    assert audit["structural_template_overlap_per_family"] == 1
    assert audit["index_instance_overlap_count"] == 0
    assert audit["template_generalization_claim_supported"] is False
    for family in audit["families"]:
        assert family["overlap_count"] == 1
        assert family["train_template_ids"] == family["val_template_ids"]
    plan = prospective_template_split_plan()
    assert plan["overlap_count"] == 0
    artifact = json.loads((g01_d01c_review_dir() / "template_split_audit.json").read_text())
    assert artifact["structural_template_overlap_count"] == 8
    assert artifact["prospective_template_disjoint_split"]["overlap_count"] == 0


def test_dual_slot_temporal_candidate_selection_exercised() -> None:
    key = torch.zeros(8)
    key[0] = 1.0
    episodic = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    episodic.keys[0] = key
    episodic.keys[1] = key.clone()
    episodic.occupancy[0] = 1.0
    episodic.occupancy[1] = 1.0
    episodic.strength[0] = 4000.0
    episodic.strength[1] = 1.0
    assert episodic.slot_status is not None
    episodic.slot_status[0] = SLOT_STATUS_SUPERSEDED
    episodic.slot_status[1] = SLOT_STATUS_CURRENT
    before_values = episodic.values.clone()
    selection = select_candidate_without_values(key, episodic)
    assert torch.equal(before_values, episodic.values)
    assert selection.selected_slot == 0
    csv_path = g01_d01c_review_dir() / "temporal_candidate_selection.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    conditions = {row["query_condition"] for row in rows}
    variants = {row["variant"] for row in rows}
    assert "A_explicit_CURRENT" in conditions
    assert "B_explicit_HISTORICAL" in conditions
    assert "C_paraphrased_CURRENT" in conditions
    assert "D_paraphrased_HISTORICAL" in conditions
    assert "E_UNSPECIFIED" in conditions
    assert "supersede" in variants
    assert "historical" in variants
    assert len(rows) >= 8
    assert "e_value_injected" in rows[0]
    assert "temporal_intent" in rows[0]
    assert "top1_slot" in rows[0]


def test_e_values_remain_uninjected_during_candidate_selection_audit() -> None:
    csv_path = g01_d01c_review_dir() / "temporal_candidate_selection.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        assert row["e_value_injected"] == "0"
        assert row["values_unchanged"] == "1"
    summary = json.loads((g01_d01c_review_dir() / "summary.json").read_text())
    assert summary["top1_sufficiency"]["values_injected"] is False
    assert summary["top1_sufficiency"]["all_values_unchanged"] is True


def test_r_state_f_and_f12_remain_blocked() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01c_review_dir() / "summary.json").read_text())
    assert summary["r_state"] == 0
    assert summary["enable_F"] is False
    assert summary["f12_implemented"] is False
    assert summary["p_sep_enabled"] is False
    assert summary["s_to_e_addressing"] is False
    assert summary["failed_f06_activated"] is False
    assert summary["failed_f09_activated_as_g01_policy"] is False
    assert summary["learned_f07_activated"] is False
    assert summary["f12_complete_release_freeze_allowed"] is False
    readiness = json.loads((g01_d01c_review_dir() / "d01d_readiness.json").read_text())
    assert readiness["trained_fevg_v1_1"] is False
    assert readiness["c01_frozen"] is False
    assert readiness["promoted_61000_run"] is False
    assert readiness["f12_implemented"] is False
    assert readiness["decision"] in {
        "READY_FOR_D01D",
        "BLOCKED_FOR_PROSPECTIVE_REDESIGN",
    }
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(USER_OBSERVED_CUMULATIVE_USD)
