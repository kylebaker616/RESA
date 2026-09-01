from __future__ import annotations

import csv
import json
from inspect import signature

import pytest
import torch

from pom_resa_full.backbone.read_interfaces import (
    MAX_DEPLOYED_TOPK,
    select_candidate_without_values,
    select_topk_candidates_without_values,
)
from pom_resa_full.config import load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_v12 import (
    TRAIN_TEMPLATE_IDS,
    VAL_TEMPLATE_IDS,
    assert_d01d0_dev_only,
    construct_query,
    query_tokens_for_extractor,
    template_split_manifest,
)
from pom_resa_full.g01_d00 import g01_config_path
from pom_resa_full.g01_d01c import (
    D01B_IMPLEMENTATION_COMMIT,
    D01B_PINNED_HASHES,
    D01B_REPORT_COMMIT,
    g01_d01c_dir,
)
from pom_resa_full.g01_d01c_external_review import (
    D01C_IMPL_COMMIT,
    D01C_PINNED_HASHES,
    D01C_REPORT_COMMIT,
    assert_d01c_artifacts_unchanged,
    g01_d01c_review_dir,
)
from pom_resa_full.g01_d01d0 import (
    D00_PINNED_HASHES,
    D01A_PINNED_HASHES,
    REVIEW_EVIDENCE_COMMIT,
    REVIEW_PINNED_HASHES,
    REVIEW_REPORT_COMMIT,
    assert_promoted_61000_untouched,
    g01_d01d0_dir,
)
from pom_resa_full.g01_d01f1_external_review import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.memory.fevg_v1_1_design import (
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
)
from pom_resa_full.memory.fevg_v1_2_design import (
    FORBIDDEN_FACTOR_LABEL_INPUTS,
    FORBIDDEN_TEMPORAL_INTENT_INPUTS,
    R_STATE,
    candidate_context_features,
    candidate_relevance_features,
    compute_query_temporal_intent,
    temporal_intent_from_query_tokens,
)
from pom_resa_full.state.schema import SLOT_STATUS_CURRENT, SLOT_STATUS_SUPERSEDED, empty_episodic
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


def test_historical_g01_artifacts_unchanged() -> None:
    d01c = g01_d01c_dir()
    for name, expected in D01C_PINNED_HASHES.items():
        assert sha256_file(d01c / name) == expected
    observed = assert_d01c_artifacts_unchanged()
    assert observed["summary.json"] == D01C_PINNED_HASHES["summary.json"]
    review = g01_d01c_review_dir()
    for name, expected in REVIEW_PINNED_HASHES.items():
        assert sha256_file(review / name) == expected
    d01b = g01_d01c_dir().parent / "G01_D01B"
    for name, expected in D01B_PINNED_HASHES.items():
        assert sha256_file(d01b / name) == expected
    registration = json.loads((g01_d01d0_dir() / "registration.json").read_text())
    assert registration["historical_hashes"]["D00"] == D00_PINNED_HASHES
    assert registration["historical_hashes"]["D01A"] == D01A_PINNED_HASHES
    assert D01C_IMPL_COMMIT == "9232f5593ab3f1a2979e2e9326e6f3fb9d395744"
    assert D01C_REPORT_COMMIT == "738b308d6b114d1801082ef20e9d490567362baa"
    assert D01B_IMPLEMENTATION_COMMIT == "2730f8df71c7f068789df9499b4783dd6417e4ec"
    assert D01B_REPORT_COMMIT == "6f2df5dc5d0e514b2699a2a1759343f3816eda31"
    assert registration["external_review_evidence_commit"] == REVIEW_EVIDENCE_COMMIT
    assert registration["external_review_report_commit"] == REVIEW_REPORT_COMMIT


def test_promoted_61000_never_runs() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01d0_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01d0_dev_only(offset=G01_PROMOTED_OFFSET)
    assert G01_DEV_OFFSET < G01_PROMOTED_OFFSET
    summary = json.loads((g01_d01d0_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["promoted_holdout_inspected"] is False
    assert summary["trained_revised_candidate"] is False
    fixture = json.loads((g01_d01d0_dir() / "revised_fixture_manifest.json").read_text())
    assert fixture["promoted"]["run"] is False
    assert fixture["promoted"]["instantiated"] is False
    assert fixture["promoted"]["evaluated"] is False


def test_temporal_intent_cannot_consume_fixture_family_or_expected_answer() -> None:
    names = set(signature(temporal_intent_from_query_tokens).parameters)
    assert names == {"query_token_ids"}
    assert names.isdisjoint(FORBIDDEN_TEMPORAL_INTENT_INPUTS)
    with pytest.raises(TypeError):
        temporal_intent_from_query_tokens((18_000,), family="historical_query")  # type: ignore[call-arg]
    with pytest.raises(InvalidConfigError, match="forbidden"):
        compute_query_temporal_intent((18_000,), family="historical_query")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        compute_query_temporal_intent((18_000,), expected_answer=7)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        compute_query_temporal_intent((18_000,), gold_temporal_label="CURRENT")
    form = construct_query(cue=18_000, designed_intent="CURRENT", template_id="train_alpha_prefix")
    tokens = query_tokens_for_extractor(form)
    assert compute_query_temporal_intent(tokens) == INTENT_CURRENT
    hist = construct_query(
        cue=18_000, designed_intent="HISTORICAL", template_id="train_alpha_prefix"
    )
    assert compute_query_temporal_intent(hist.tokens) == INTENT_HISTORICAL
    unspecified = construct_query(
        cue=18_000, designed_intent="UNSPECIFIED", template_id="train_alpha_prefix"
    )
    assert compute_query_temporal_intent(unspecified.tokens) == INTENT_UNSPECIFIED
    provenance = json.loads((g01_d01d0_dir() / "temporal_intent_provenance.json").read_text())
    assert provenance["consumes_fixture_family"] is False
    assert provenance["consumes_expected_answer"] is False


def test_template_train_validation_overlap_is_zero() -> None:
    plan = template_split_manifest()
    assert plan["overlap_count"] == 0
    assert set(TRAIN_TEMPLATE_IDS).isdisjoint(VAL_TEMPLATE_IDS)
    fixture = json.loads((g01_d01d0_dir() / "revised_fixture_manifest.json").read_text())
    assert fixture["overlap_count"] == 0
    train = set(fixture["train_template_ids"])
    val = set(fixture["val_template_ids"])
    assert train.isdisjoint(val)
    csv_path = g01_d01d0_dir() / "temporal_intent_validation.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    train_ids = {r["template_id"] for r in rows if r["split"] == "train"}
    val_ids = {r["template_id"] for r in rows if r["split"] == "val"}
    assert train_ids.isdisjoint(val_ids)


def test_topk_is_bounded_and_only_topk_candidates_are_eligible() -> None:
    key = torch.zeros(8)
    key[0] = 1.0
    episodic = empty_episodic(n_slots=8, key_dim=8, value_dim=8)
    for i in range(6):
        episodic.keys[i] = key.clone()
        episodic.keys[i, 1] = float(i) * 0.01
        episodic.occupancy[i] = 1.0
        assert episodic.slot_status is not None
        episodic.slot_status[i] = SLOT_STATUS_CURRENT
    query = key.clone()
    selected = select_topk_candidates_without_values(query, episodic, k=4)
    assert selected.k == 4
    assert len(selected.candidates) == 4
    assert len(selected.eligible_slots) == 4
    assert MAX_DEPLOYED_TOPK == 8
    decision = json.loads((g01_d01d0_dir() / "topk_selection_decision.json").read_text())
    assert decision["unbounded_all_slot_not_deployed"] is True
    assert decision["do_not_silently_use_k_32"] is True
    assert decision["evaluated_k"] == [2, 4, 8]
    architecture = json.loads((g01_d01d0_dir() / "revised_architecture.json").read_text())
    if architecture["k"] is not None:
        assert int(architecture["k"]) <= 8
        assert int(architecture["k"]) in {2, 4, 8}


def test_e_values_unused_during_keyside_retrieval() -> None:
    key = torch.zeros(8)
    key[0] = 1.0
    episodic = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    episodic.keys[0] = key
    episodic.keys[1] = key.clone()
    episodic.occupancy[0] = 1.0
    episodic.occupancy[1] = 1.0
    episodic.values[0] = torch.ones(8)
    episodic.values[1] = torch.full((8,), 7.0)
    assert episodic.slot_status is not None
    episodic.slot_status[0] = SLOT_STATUS_SUPERSEDED
    episodic.slot_status[1] = SLOT_STATUS_CURRENT
    before = episodic.values.clone()
    topk = select_topk_candidates_without_values(key, episodic, k=2)
    top1 = select_candidate_without_values(key, episodic)
    assert torch.equal(before, episodic.values)
    assert topk.candidates
    assert top1.selected_slot is not None
    csv_path = g01_d01d0_dir() / "topk_rank_recall.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        assert row["e_value_injected"] == "0"
        assert row["values_unchanged"] == "1"


def test_candidate_context_and_relevance_cannot_consume_target_labels() -> None:
    hidden = torch.ones(8)
    key = torch.zeros(8)
    key[0] = 1.0
    out = candidate_context_features(hidden, hidden, key, feature_set="relation")
    assert len(out) == 12
    with pytest.raises(InvalidConfigError, match="forbidden"):
        candidate_context_features(hidden, hidden, key, feature_set="s_only", context_valid=True)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        candidate_context_features(hidden, hidden, key, feature_set="s_only", family="x")
    feats = candidate_relevance_features(
        cosine_score=0.9,
        rank=1,
        score_to_best=0.0,
        gap_to_next=0.1,
        query_key_cosine=0.9,
    )
    assert feats[0] == pytest.approx(0.9)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        candidate_relevance_features(
            cosine_score=0.9,
            rank=1,
            score_to_best=0.0,
            gap_to_next=0.1,
            query_key_cosine=0.9,
            expected_answer=3,
        )
    with pytest.raises(InvalidConfigError, match="forbidden"):
        candidate_relevance_features(
            cosine_score=0.9,
            rank=1,
            score_to_best=0.0,
            gap_to_next=0.1,
            query_key_cosine=0.9,
            relevant=True,
        )
    names = set(signature(candidate_context_features).parameters)
    assert names.isdisjoint(FORBIDDEN_FACTOR_LABEL_INPUTS - {"kwargs"})


def test_shadow_branch_no_writes_and_state_hash_unchanged() -> None:
    shadow = json.loads((g01_d01d0_dir() / "shadow_read_decision.json").read_text())
    assert shadow["writes"] is False
    assert shadow["canonical_state_hash_unchanged"] is True
    assert shadow["persistent_bytes_added"] == 0
    assert shadow["use_cache"] is False
    assert shadow["committed_as_output"] is False
    assert shadow["not_trajectory_state"] is True


def test_r_state_f_learned_f07_p_sep_f12_remain_off() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01d0_dir() / "summary.json").read_text())
    assert summary["r_state"] == R_STATE
    assert summary["enable_F"] is False
    assert summary["f12_implemented"] is False
    assert summary["p_sep_enabled"] is False
    assert summary["s_to_e_addressing"] is False
    assert summary["failed_f06_activated"] is False
    assert summary["failed_f09_activated_as_g01_policy"] is False
    assert summary["learned_f07_activated"] is False
    assert summary["f12_complete_release_freeze_allowed"] is False
    census = json.loads((g01_d01d0_dir() / "state_census.json").read_text())
    assert census["r_state"] == 0
    assert census["total_logical_bytes"] == 262656
    readiness = json.loads((g01_d01d0_dir() / "d01d1_readiness.json").read_text())
    assert readiness["trained_revised_candidate"] is False
    assert readiness["c01_frozen"] is False
    assert readiness["promoted_61000_untouched"] is True
    assert readiness["f12_implemented"] is False
    assert readiness["decision"] in {
        "READY_FOR_G01_D01D1",
        "BLOCKED_FOR_FURTHER_REDESIGN",
    }
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(USER_OBSERVED_CUMULATIVE_USD)
    assert summary["s_causal_governance_contribution_earned"] is False
