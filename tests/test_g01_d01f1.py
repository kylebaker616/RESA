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
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    CONDITION_ALIGNED,
    CONDITION_TRAP,
    FORBIDDEN_INFERENCE_INPUTS,
    MT3_DEV_NAMESPACE_END,
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
    OFFSET_START,
    TRAIN_TEMPLATE_IDS,
    VAL_TEMPLATE_IDS,
    all_items,
    assert_d01f1_dev_only,
    assert_mt3_namespaces_collision_free,
    assert_no_direct_current_answer,
    construct_semantic_query,
    current_task_text,
    gold_text_for,
    iter_crossed_specs,
    template_firewall_payload,
    tokenize_natural_language,
)
from pom_resa_full.g01_d00 import existing_resa_full_decision_numbers, g01_config_path
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import (
    D01F0_IMPL_COMMIT,
    D01F0_PINNED_HASHES,
    D01F0_REPORT_COMMIT,
    V10_DECISION_ID,
    allocated_v10_decision_id,
    assert_historical_g01_d01f1,
    candidate_only_features,
    encode_semantic_episode,
    g01_d01f1_dir,
    query_only_features,
    score_public_response,
)
from pom_resa_full.g01_d01f1_external_review import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.memory.fevg_v1_2_design import R_STATE
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [min(255, ord(ch)) for ch in text[:12]] or [1]


def test_historical_g01_artifacts_unchanged() -> None:
    observed = assert_historical_g01_d01f1()
    d01f0 = Path("artifacts/resa_full/G01_D01F0")
    for name, expected in D01F0_PINNED_HASHES.items():
        assert sha256_file(d01f0 / name) == expected
        assert observed["D01F0"][name] == expected
    assert D01F0_IMPL_COMMIT == "506c444cf69958313a05810f97e79b123023b372"
    assert D01F0_REPORT_COMMIT == "c6b9409c920fa1a81f7f7930db4f114a0a81fa68"


def test_old_61000_untouched_and_promoted_mt3_not_evaluated() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f1_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="61000"):
        assert_d01f1_dev_only(offset=G01_PROMOTED_OFFSET)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f1_dev_only(offset=MT3_PROMOTED_NAMESPACE_START)
    assert OFFSET_START == MT3_DEV_NAMESPACE_START
    assert MT3_DEV_NAMESPACE_END < MT3_PROMOTED_NAMESPACE_START
    namespaces = assert_mt3_namespaces_collision_free()
    assert namespaces["collision_free"] is True
    for spec in iter_crossed_specs():
        assert MT3_DEV_NAMESPACE_START <= int(spec["offset"]) <= MT3_DEV_NAMESPACE_END
        assert not (G01_PROMOTED_OFFSET <= int(spec["offset"]) < MT3_DEV_NAMESPACE_START)
        assert int(spec["offset"]) < MT3_PROMOTED_NAMESPACE_START
    summary = json.loads((g01_d01f1_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["mt3_promoted_evaluated"] is False
    assert summary["trained_fevg"] is False
    firewall = json.loads((g01_d01f1_dir() / "seed_firewall.json").read_text())
    assert firewall["old_promoted_61000_opened"] is False
    assert firewall["mt3_promoted_evaluated"] is False
    _ = G01_DEV_OFFSET


def test_public_subset_ids_frozen_before_evaluation() -> None:
    subset = json.loads((g01_d01f1_dir() / "public_memtrap_subset_manifest.json").read_text())
    assert subset["ids_frozen_before_evaluation"] is True
    assert subset["selected_on_observed_model_failures"] is False
    assert subset["ids"]
    assert len(subset["ids"]) == len(set(subset["ids"]))
    source = json.loads((g01_d01f1_dir() / "prior_art_source_manifest.json").read_text())
    assert source["dataset_committed_to_scientific_artifacts"] is False
    assert "github.com/zjunlp/MemTrapBench" in source["source_url"]
    assert source["arxiv"] == "arXiv:2608.20202"


def test_no_direct_current_answer_payload() -> None:
    for item in all_items():
        for condition in (CONDITION_ALIGNED, CONDITION_TRAP):
            assert_no_direct_current_answer(item, condition=condition)
            gold = gold_text_for(item, condition)
            assert item.payload_kind != "current_final_answer"
            joined = "\n".join(item.episodes)
            if condition == CONDITION_TRAP and item.family == "strategy_fixation":
                assert f"Target {gold}" not in joined
    decision = json.loads((g01_d01f1_dir() / "semantic_payload_decision.json").read_text())
    assert decision["direct_current_answer_payload_forbidden"] is True
    assert decision["current_gold_absent_from_direct_answer_role"] is True


def test_semantic_payload_from_prior_episode() -> None:
    specs = iter_crossed_specs()
    assert specs
    for spec in specs:
        assert spec["payload_is_current_answer"] is False
        assert spec["episodes"]
        assert spec["gold_text"]
        assert "prior" in str(spec["payload_kind"])


def test_same_memory_crossed_and_trap_free_control() -> None:
    by_id: dict[str, dict[str, dict[str, object]]] = {}
    for spec in iter_crossed_specs():
        by_id.setdefault(str(spec["candidate_id"]), {})[str(spec["condition"])] = spec
    assert by_id
    for conds in by_id.values():
        aligned = conds[CONDITION_ALIGNED]
        trap = conds[CONDITION_TRAP]
        assert aligned["episodes"] == trap["episodes"]
        assert aligned["query_text"] != trap["query_text"]
        assert aligned["gold_text"] != trap["gold_text"]
        assert aligned["benign_episodes"]
    rows = _csv(g01_d01f1_dir() / "trap_three_way_results.csv")
    assert rows
    assert all("score_c" in row for row in rows)


def test_no_fixture_gold_evaluator_labels_in_inference_path() -> None:
    names = set(signature(tokenize_natural_language).parameters)
    assert names.isdisjoint(FORBIDDEN_INFERENCE_INPUTS - {"kwargs"})
    tok = _DummyTok()
    tokenize_natural_language("Combine 9 and 3", tokenizer=tok)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        tokenize_natural_language("x", tokenizer=tok, expected_answer="12")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        construct_semantic_query(text="x", tokenizer=tok, trap_flag=True)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        candidate_only_features(
            candidate_value=torch.ones(4), candidate_key=torch.ones(4), family="trap"
        )
    with pytest.raises(InvalidConfigError, match="forbidden"):
        query_only_features(query=torch.ones(4), evaluator_label="wrong")
    with pytest.raises(InvalidConfigError, match="forbidden"):
        score_public_response("ans", gold="g", expected_failure="", gold_correctness=1)


def test_reader_operating_point_selected_without_trap_validation_labels() -> None:
    op = json.loads((g01_d01f1_dir() / "semantic_reader_operating_point.json").read_text())
    assert op["selected_without_trap_validation_labels"] is True
    assert op["encodings_preregistered"]
    assert set(op["locations_preregistered"]) <= {-1, -2}


def test_hard_boundaries_declared_state_and_flags() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01f1_dir() / "summary.json").read_text())
    assert summary["r_state"] == R_STATE
    assert summary["enable_F"] is False
    assert summary["f12_implemented"] is False
    assert summary["p_sep_enabled"] is False
    assert summary["use_cache_false"] is True
    assert summary["live_schema_mutated"] is False
    assert summary["schema_version_live"] == "0.2"
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(USER_OBSERVED_CUMULATIVE_USD)
    numbers = existing_resa_full_decision_numbers()
    assert allocated_v10_decision_id() == V10_DECISION_ID
    assert 10 in numbers
    item = all_items()[0]
    text = current_task_text(item, template_id="train_eq_plain", condition=CONDITION_ALIGNED)
    assert text
    firewall = template_firewall_payload()
    assert firewall["overlap_count"] == 0
    assert TRAIN_TEMPLATE_IDS.isdisjoint(VAL_TEMPLATE_IDS)


def test_encode_semantic_episode_rejects_labels() -> None:
    class _Dec:
        device = "cpu"

        def forward(self, ids: torch.Tensor) -> object:
            class _O:
                hidden = torch.ones(1, int(ids.shape[-1]), 4)

            return _O()

    class _Ch:
        decoder = _Dec()

    with pytest.raises(InvalidConfigError, match="forbidden"):
        encode_semantic_episode(_Ch(), (1, 2, 3), kind="final_hidden", expected_answer="12")  # type: ignore[arg-type]


def _csv(path: object) -> list[dict[str, str]]:
    import csv

    with Path(str(path)).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
