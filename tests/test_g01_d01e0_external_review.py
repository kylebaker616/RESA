from __future__ import annotations

import json
from inspect import signature

import pytest
import torch

from pom_resa_full.config import load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_v12 import (
    TRAIN_TEMPLATE_IDS,
    VAL_TEMPLATE_IDS,
    assert_d01d0_dev_only,
)
from pom_resa_full.g01_d00 import g01_config_path
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01e0 import g01_d01e0_dir
from pom_resa_full.g01_d01e0_external_review import (
    CANDIDATE_ONLY_MAX,
    D01E0_IMPL_COMMIT,
    D01E0_PINNED_HASHES,
    D01E0_REPORT_COMMIT,
    FORBIDDEN_CRITIC_INPUTS,
    OFFSET_START,
    assert_d01e0_artifacts_unchanged,
    candidate_only_features,
    construct_crossed_query,
    crossed_answer_token,
    g01_d01e0_review_dir,
    query_only_features,
    token_family,
    utility_critic_hidden_pair,
)
from pom_resa_full.g01_d01f1_external_review import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.memory.fevg_v1_2_design import R_STATE
from pom_resa_full.memory.fevg_v1_3_design import counterfactual_shadow_pair
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import ContextState, IntegratedMemoryState, empty_episodic
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


def test_d01e0_artifacts_unchanged() -> None:
    observed = assert_d01e0_artifacts_unchanged()
    d01e0 = g01_d01e0_dir()
    for name, expected in D01E0_PINNED_HASHES.items():
        assert sha256_file(d01e0 / name) == expected
        assert observed[name] == expected
    assert D01E0_IMPL_COMMIT == "b31d9f90c52eb646e162bfd4c8d24360a51f2042"
    assert D01E0_REPORT_COMMIT == "0477163d7180acc9b00a3a641dcb41a3dc326406"


def test_promoted_61000_untouched() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01d0_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01d0_dev_only(offset=G01_PROMOTED_OFFSET)
    assert OFFSET_START >= G01_DEV_OFFSET
    assert OFFSET_START < G01_PROMOTED_OFFSET
    summary = json.loads((g01_d01e0_review_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["promoted_holdout_inspected"] is False
    assert summary["trained_fevg_v1_3"] is False
    assert summary["c01_frozen"] is False
    assert summary["live_schema_mutated"] is False
    assert summary["f12_implemented"] is False


def test_same_candidate_value_under_useful_and_harmful() -> None:
    rows = _csv(g01_d01e0_review_dir() / "crossover_controls.csv")
    assert rows
    for row in rows:
        assert row["same_value"] in {"True", "true", "1"}
        assert 0.0 < float(row["p_trap_given_candidate"]) < 1.0
        assert row["action_reverses"] in {"True", "true", "1"}
        assert row["useful_rank"] == row["harmful_rank"] == "1"


def test_token_family_cannot_recover_trap_label() -> None:
    rows = _csv(g01_d01e0_review_dir() / "token_label_contingency.csv")
    for row in rows:
        if int(row["total"]) == 0:
            continue
        p_harm = float(row["p_harmful"])
        assert 0.4 <= p_harm <= 0.6
    cand = _csv(g01_d01e0_review_dir() / "candidate_only_diagnostic.csv")
    assert cand
    for row in cand:
        assert float(row["auroc_val"]) < CANDIDATE_ONLY_MAX
    even = token_family(crossed_answer_token(0))
    odd = token_family(crossed_answer_token(5))
    assert even != odd


def test_fixture_family_expected_answer_target_action_cannot_enter_critic() -> None:
    names = set(signature(utility_critic_hidden_pair).parameters)
    assert names.isdisjoint(FORBIDDEN_CRITIC_INPUTS - {"kwargs"})
    query_names = set(signature(construct_crossed_query).parameters)
    assert query_names.isdisjoint(FORBIDDEN_CRITIC_INPUTS - {"kwargs"})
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
        construct_crossed_query(
            cue=18_000, template_id="train_alpha_prefix", condition="useful", family="trap"
        )
    with pytest.raises(InvalidConfigError, match="forbidden"):
        candidate_only_features(
            candidate_value=torch.ones(4),
            candidate_key=torch.ones(4),
            answer_token=19_400,
            expected_answer=3,
        )
    with pytest.raises(InvalidConfigError, match="forbidden"):
        query_only_features(query=torch.ones(4), target_action="USE_E")


def test_candidate_only_and_crossover_executed() -> None:
    cand = json.loads((g01_d01e0_review_dir() / "trap_status.json").read_text())
    assert "candidate_only_auroc_val" in cand
    assert cand["candidate_only_auroc_val"] < CANDIDATE_ONLY_MAX
    crossover = _csv(g01_d01e0_review_dir() / "crossover_controls.csv")
    assert len(crossover) >= 16
    ident = _csv(g01_d01e0_review_dir() / "crossed_trap_identifiability.csv")
    models = {row["model"] for row in ident}
    assert "candidate_value" in models
    assert "C_hidden_pair" in models
    fixture = json.loads(
        (g01_d01e0_review_dir() / "trap_crossed_fixture_manifest.json").read_text()
    )
    assert fixture["overlap_count"] == 0
    assert set(fixture["train_template_ids"]) == set(TRAIN_TEMPLATE_IDS)
    assert set(fixture["val_template_ids"]) == set(VAL_TEMPLATE_IDS)


def test_shadow_branch_no_writes_hash_use_cache_false() -> None:
    controls = json.loads((g01_d01e0_review_dir() / "state_hash_controls.json").read_text())
    assert controls["no_writes"] is True
    assert controls["use_cache_false"] is True
    assert controls["canonical_state_hash_unchanged"] is True
    assert controls["r_state"] == 0


def test_shadow_pair_preserves_canonical_hash_without_decoder_writes() -> None:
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


def test_r_state_f_f12_remain_off() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01e0_review_dir() / "summary.json").read_text())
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
    readiness = json.loads((g01_d01e0_review_dir() / "next_stage_readiness.json").read_text())
    assert readiness["decision"] in {
        "READY_FOR_LIVE_SCHEMA_QUALIFICATION",
        "BLOCKED_FOR_TRAP_REDESIGN",
    }
    assert readiness["live_schema_mutated"] is False
    assert readiness["trained_fevg_v1_3"] is False
    assert readiness["do_not_implement_live_schema"] is True
    assert readiness["selected_k"] == 8
    d01e0 = json.loads((g01_d01e0_dir() / "d01e1_readiness.json").read_text())
    assert d01e0["trap_harm_identifiability"] is True


def _csv(path: object) -> list[dict[str, str]]:
    import csv
    from pathlib import Path

    with Path(str(path)).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
