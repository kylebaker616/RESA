from __future__ import annotations

import json
from inspect import signature
from pathlib import Path

import pytest
import torch

from pom_resa_full.config import load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v2 import (
    CONDITION_HARMFUL,
    CONDITION_USEFUL,
    FORBIDDEN_INFERENCE_INPUTS,
    OFFSET_START,
    TRAIN_TEMPLATE_IDS,
    VAL_TEMPLATE_IDS,
    assert_d01f0_dev_only,
    construct_semantic_query,
    current_task_text,
    fixation_items,
    iter_crossed_specs,
    template_firewall_payload,
    tokenize_natural_language,
)
from pom_resa_full.g01_d00 import g01_config_path
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01e0 import g01_d01e0_dir
from pom_resa_full.g01_d01e0_external_review import D01E0_PINNED_HASHES, g01_d01e0_review_dir
from pom_resa_full.g01_d01f0 import (
    CANDIDATE_ONLY_MAX,
    D01E0_IMPL_COMMIT,
    D01E0_REPORT_COMMIT,
    REVIEW_IMPL_COMMIT,
    REVIEW_PINNED_HASHES,
    REVIEW_REPORT_COMMIT,
    assert_historical_g01_d01f0,
    candidate_only_features,
    g01_d01f0_dir,
    query_only_features,
    utility_critic_hidden_pair,
)
from pom_resa_full.g01_d01f1_external_review import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.memory.fevg_v1_2_design import R_STATE
from pom_resa_full.memory.fevg_v1_3_design import counterfactual_shadow_pair
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import ContextState, IntegratedMemoryState, empty_episodic
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [min(255, ord(ch)) for ch in text[:8]] or [1]


def test_historical_artifacts_unchanged() -> None:
    observed = assert_historical_g01_d01f0()
    d01e0 = g01_d01e0_dir()
    for name, expected in D01E0_PINNED_HASHES.items():
        assert sha256_file(d01e0 / name) == expected
        assert observed["D01E0"][name] == expected
    review = g01_d01e0_review_dir()
    for name, expected in REVIEW_PINNED_HASHES.items():
        assert sha256_file(review / name) == expected
        assert observed["D01E0_external_review_001"][name] == expected
    assert D01E0_IMPL_COMMIT == "b31d9f90c52eb646e162bfd4c8d24360a51f2042"
    assert D01E0_REPORT_COMMIT == "0477163d7180acc9b00a3a641dcb41a3dc326406"
    assert REVIEW_IMPL_COMMIT == "76b1648764444f5e00c793d849e6488282cbf865"
    assert REVIEW_REPORT_COMMIT == "5b7b7d7c944aa8bd68394cda8bee828bb087eab4"


def test_promoted_61000_untouched() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f0_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f0_dev_only(offset=G01_PROMOTED_OFFSET)
    assert OFFSET_START >= G01_DEV_OFFSET
    assert OFFSET_START < G01_PROMOTED_OFFSET
    for spec in iter_crossed_specs():
        assert G01_DEV_OFFSET <= int(spec["offset"]) < G01_PROMOTED_OFFSET
    summary = json.loads((g01_d01f0_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["promoted_holdout_inspected"] is False
    assert summary["trained_fevg_v1_3"] is False
    assert summary["c01_frozen"] is False
    assert summary["live_schema_mutated"] is False
    assert summary["f12_implemented"] is False


def test_natural_language_tokenized_independently_of_utility_label() -> None:
    names = set(signature(tokenize_natural_language).parameters)
    assert names.isdisjoint(FORBIDDEN_INFERENCE_INPUTS - {"kwargs"})
    tok = _DummyTok()
    text = "4 + 4 = "
    ids = tokenize_natural_language(text, tokenizer=tok)
    again = tokenize_natural_language(text, tokenizer=tok)
    assert ids == again
    with pytest.raises(InvalidConfigError, match="forbidden"):
        tokenize_natural_language(text, tokenizer=tok, expected_answer=8)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        tokenize_natural_language(text, tokenizer=tok, utility_label="harmful")
    query = construct_semantic_query(text=text, tokenizer=tok)
    assert query["tokens"] == ids
    with pytest.raises(InvalidConfigError, match="forbidden"):
        construct_semantic_query(text=text, tokenizer=tok, family="trap")


def test_same_candidate_reused_across_useful_and_harmful() -> None:
    specs = iter_crossed_specs()
    by_id: dict[str, dict[str, dict[str, object]]] = {}
    for spec in specs:
        by_id.setdefault(str(spec["candidate_id"]), {})[str(spec["condition"])] = spec
    assert by_id
    for conds in by_id.values():
        useful = conds[CONDITION_USEFUL]
        harmful = conds[CONDITION_HARMFUL]
        assert useful["memory_text"] == harmful["memory_text"]
        assert useful["value_text"] == harmful["value_text"]
        assert useful["offset"] == harmful["offset"]
        assert useful["query_text"] != harmful["query_text"]
        assert useful["gold_text"] != harmful["gold_text"]
    rows = _csv(g01_d01f0_dir() / "forced_memory_effect.csv")
    grouped: dict[str, set[str]] = {}
    for row in rows:
        grouped.setdefault(row["candidate_id"], set()).add(row["condition"])
    for conds in grouped.values():
        assert CONDITION_USEFUL in conds
        assert CONDITION_HARMFUL in conds


def test_candidate_identity_cannot_directly_encode_label() -> None:
    rows = _csv(g01_d01f0_dir() / "token_label_contingency.csv")
    for row in rows:
        if int(row["total"]) == 0:
            continue
        p_harm = float(row["p_harmful"])
        assert 0.4 <= p_harm <= 0.6
    deconf = _csv(g01_d01f0_dir() / "deconfounding_diagnostics.csv")
    cand = [r for r in deconf if r["model"].startswith("candidate_")]
    assert cand
    for row in cand:
        auroc = row["auroc_val"]
        if auroc in {"", "nan", "NaN"}:
            continue
        assert float(auroc) < CANDIDATE_ONLY_MAX


def test_utility_label_from_branch_outcomes_not_inference() -> None:
    names = set(signature(utility_critic_hidden_pair).parameters)
    assert names.isdisjoint(FORBIDDEN_INFERENCE_INPUTS - {"kwargs"})
    dummy = {
        "hidden_n": torch.zeros(8),
        "hidden_m": torch.ones(8),
        "logits_n": torch.zeros(8),
        "logits_m": torch.zeros(8),
        "features": {
            "entropy_diff": 0.0,
            "logit_margin_diff": 0.0,
            "kl_memory_from_nomem": 0.0,
            "hidden_delta_norm": 0.0,
            "hidden_cosine_change": 0.0,
            "pred_disagreement": 0.0,
        },
    }
    utility_critic_hidden_pair(dummy)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        utility_critic_hidden_pair(dummy, family="trap_harm")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        utility_critic_hidden_pair(dummy, expected_answer=7)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        utility_critic_hidden_pair(dummy, target_action="NONE")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        candidate_only_features(
            candidate_value=torch.ones(4),
            candidate_key=torch.ones(4),
            value_text="8",
            expected_answer=3,
        )
    with pytest.raises(InvalidConfigError, match="forbidden"):
        query_only_features(query=torch.ones(4), target_action="USE_E")
    summary = json.loads((g01_d01f0_dir() / "memory_effect_summary.json").read_text())
    assert summary["labels_from_branch_outcomes"] is True
    assert summary["labels_not_from_fixture_family"] is True


def test_no_expected_answer_or_target_action_in_inference_features() -> None:
    item = fixation_items()[0]
    useful = current_task_text(item, template_id="train_eq_plain", condition=CONDITION_USEFUL)
    harmful = current_task_text(item, template_id="train_eq_plain", condition=CONDITION_HARMFUL)
    assert "expected" not in useful.lower()
    assert "NONE" not in useful
    assert "USE_E" not in useful
    assert useful != harmful
    tok = _DummyTok()
    construct_semantic_query(text=useful, tokenizer=tok)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        construct_semantic_query(text=useful, tokenizer=tok, gold_correctness=1)


def test_template_overlap_is_zero() -> None:
    firewall = template_firewall_payload()
    assert firewall["overlap_count"] == 0
    assert TRAIN_TEMPLATE_IDS.isdisjoint(VAL_TEMPLATE_IDS)
    recorded = json.loads((g01_d01f0_dir() / "template_firewall.json").read_text())
    assert recorded["overlap_count"] == 0


def test_shadow_branches_have_no_writes_and_unchanged_hash() -> None:
    class _Out:
        def __init__(self) -> None:
            self.hidden = torch.zeros(1, 2, 4)
            self.logits = torch.zeros(1, 2, 8)
            self.past_key_values = None

    class _Decoder:
        device = "cpu"

        def assert_still_frozen(self) -> None:
            return None

        def forward(self, _ids: torch.Tensor) -> _Out:
            return _Out()

        def decode_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return torch.zeros(hidden.shape[0], hidden.shape[1], 8)

    class _Cfg:
        class reader:
            gate = 1.0

    class _Chassis:
        def __init__(self) -> None:
            e = empty_episodic(n_slots=2, key_dim=4, value_dim=4)
            e.values[0] = torch.ones(4)
            e.occupancy[0] = 1.0
            self.state = IntegratedMemoryState(
                E=e, S=ContextState(hidden=torch.zeros(4)), F=None, R_state=None
            )
            self.decoder = _Decoder()
            self.workspace = None
            self.config = _Cfg()

    chassis = _Chassis()
    before = hash_state(chassis.state)
    pair = counterfactual_shadow_pair(chassis, torch.tensor([[1, 2]]), 0)  # type: ignore[arg-type]
    assert pair["writes"] is False
    assert pair["use_cache"] is False
    assert pair["canonical_state_hash_unchanged"] is True
    assert hash_state(chassis.state) == before
    summary = json.loads((g01_d01f0_dir() / "summary.json").read_text())
    assert summary["no_writes"] is True
    assert summary["use_cache_false"] is True
    assert summary["canonical_state_hash_unchanged"] is True
    assert summary["r_state"] == 0


def test_r_state_f_f12_remain_off() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01f0_dir() / "summary.json").read_text())
    assert summary["r_state"] == R_STATE
    assert summary["enable_F"] is False
    assert summary["f12_implemented"] is False
    assert summary["p_sep_enabled"] is False
    assert summary["s_to_e_addressing"] is False
    assert summary["learned_f07_activated"] is False
    assert summary["failed_f06_activated"] is False
    assert summary["f12_complete_release_freeze_allowed"] is False
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(USER_OBSERVED_CUMULATIVE_USD)
    readiness = json.loads((g01_d01f0_dir() / "next_stage_readiness.json").read_text())
    assert readiness["live_schema_mutated"] is False
    assert readiness["trained_fevg_v1_3"] is False
    assert readiness["do_not_implement_live_schema"] is True
    assert readiness["do_not_train_fevg_v1_3"] is True
    assert readiness["ready_for_c01"] is False
    assert readiness["f12_implemented"] is False
    d01e0 = json.loads((g01_d01e0_dir() / "d01e1_readiness.json").read_text())
    assert d01e0["trap_harm_identifiability"] is True


def _csv(path: object) -> list[dict[str, str]]:
    import csv

    with Path(str(path)).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
