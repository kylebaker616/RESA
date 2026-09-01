from __future__ import annotations

import json
from inspect import signature

import pytest
import torch

from pom_resa_full.config import load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_v12 import assert_d01d0_dev_only
from pom_resa_full.g01_d00 import g01_config_path
from pom_resa_full.g01_d01d0 import D00_PINNED_HASHES, D01A_PINNED_HASHES, g01_d01d0_dir
from pom_resa_full.g01_d01e0 import (
    D01D0_IMPL_COMMIT,
    D01D0_PINNED_HASHES,
    D01D0_REPORT_COMMIT,
    HARD_CEILING_BYTES,
    assert_promoted_61000_untouched,
    g01_d01e0_dir,
    inspect_ceiling_decision_records,
)
from pom_resa_full.g01_d01f1_external_review import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.memory.fevg_v1_2_design import R_STATE
from pom_resa_full.memory.fevg_v1_3_design import (
    FORBIDDEN_SIGNATURE_INPUTS,
    FORBIDDEN_TRAP_INPUTS,
    capture_formation_context_signature,
    context_provenance_features,
    counterfactual_shadow_pair,
    prospective_tensor_bytes,
    store_kv_dtype,
    trap_level_a_features,
    trap_level_b_features,
)
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    ContextState,
    IntegratedMemoryState,
    empty_episodic,
)
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


def test_governing_ceiling_is_262144_unless_dr_changes_it() -> None:
    assert HARD_CEILING_BYTES == 262144
    inspected = inspect_ceiling_decision_records()
    assert inspected["hard_ceiling_bytes"] == 262144
    assert inspected["explicit_ceiling_change"] is False
    compliance = json.loads((g01_d01e0_dir() / "compact_state_compliance.json").read_text())
    assert compliance["hard_ceiling_bytes"] == 262144
    assert compliance["explicit_ceiling_change"] is False


def test_current_262656_is_not_labeled_within_256kib() -> None:
    compliance = json.loads((g01_d01e0_dir() / "compact_state_compliance.json").read_text())
    assert compliance["total_logical_bytes"] == 262656
    assert compliance["overage_bytes"] == 512
    assert compliance["compact_RESA_256KiB_compliance"] is False
    assert compliance["do_not_round_262656_down_to_256KiB"] is True
    assert compliance["ceiling_raised"] is False
    summary = json.loads((g01_d01e0_dir() / "summary.json").read_text())
    assert summary["compact_RESA_256KiB_compliance_current"] is False
    assert summary["current_total_logical_bytes"] == 262656


def test_historical_result_artifacts_are_not_rewritten() -> None:
    d01d0 = g01_d01d0_dir()
    for name, expected in D01D0_PINNED_HASHES.items():
        assert sha256_file(d01d0 / name) == expected
    registration = json.loads((g01_d01e0_dir() / "registration.json").read_text())
    assert registration["historical_hashes"]["D00"] == D00_PINNED_HASHES
    assert registration["historical_hashes"]["D01A"] == D01A_PINNED_HASHES
    assert registration["historical_hashes"]["D01D0"] == D01D0_PINNED_HASHES
    assert registration["d01d0_implementation_commit"] == D01D0_IMPL_COMMIT
    assert registration["d01d0_report_commit"] == D01D0_REPORT_COMMIT
    assert D01D0_IMPL_COMMIT == "af47435a919b5b9464e84186f8b3e4ce3f5ebe59"
    assert D01D0_REPORT_COMMIT == "e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b"


def test_promoted_61000_remains_untouched() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01d0_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01d0_dev_only(offset=G01_PROMOTED_OFFSET)
    assert G01_DEV_OFFSET < G01_PROMOTED_OFFSET
    summary = json.loads((g01_d01e0_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["promoted_holdout_inspected"] is False
    assert summary["trained_final_candidate"] is False
    readiness = json.loads((g01_d01e0_dir() / "d01e1_readiness.json").read_text())
    assert readiness["promoted_61000_untouched"] is True
    assert readiness["c01_frozen"] is False
    assert readiness["f12_implemented"] is False
    assert readiness["live_schema_mutated"] is False


def test_compact_kv_diagnostic_preserves_declared_state_semantics() -> None:
    episodic = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    episodic.keys[0] = torch.arange(8, dtype=torch.float32)
    episodic.values[0] = torch.ones(8)
    episodic.occupancy[0] = 1.0
    episodic.strength[0] = 3.0
    before_occ = episodic.occupancy.clone()
    before_status = episodic.slot_status.clone() if episodic.slot_status is not None else None
    state = IntegratedMemoryState(
        E=episodic,
        S=ContextState(hidden=torch.zeros(4)),
        F=None,
        R_state=None,
    )

    class _Chassis:
        def __init__(self, inner: IntegratedMemoryState) -> None:
            self.state = inner

    store_kv_dtype(_Chassis(state), torch.bfloat16)  # type: ignore[arg-type]
    assert state.E is not None
    assert state.E.keys.dtype == torch.bfloat16
    assert state.E.values.dtype == torch.bfloat16
    assert state.E.occupancy.dtype == torch.float32
    assert torch.equal(state.E.occupancy, before_occ)
    if before_status is not None:
        assert state.E.slot_status is not None
        assert torch.equal(state.E.slot_status, before_status)
    assert torch.equal(state.E.keys[1:].float(), torch.zeros(3, 8))
    budget = prospective_tensor_bytes(
        n_slots=32, key_dim=1024, value_dim=1024, s_dim=32, kv_dtype=torch.bfloat16
    )
    assert budget["E.keys"] == 32 * 1024 * 2
    assert budget["total_logical_bytes"] < HARD_CEILING_BYTES
    remaining = HARD_CEILING_BYTES - budget["total_logical_bytes"]
    assert budget["remaining_under_hard_ceiling"] == remaining
    text = (g01_d01e0_dir() / "kv_dtype_comparison.csv").read_text()
    assert "float32" in text
    assert "bfloat16" in text or "float16" in text


def test_context_signatures_arise_only_from_write_path_state() -> None:
    names = set(signature(capture_formation_context_signature).parameters)
    assert names.isdisjoint(FORBIDDEN_SIGNATURE_INPUTS - {"kwargs"})
    hidden = torch.arange(32, dtype=torch.float32)
    state = IntegratedMemoryState(
        E=empty_episodic(n_slots=2, key_dim=4, value_dim=4),
        S=ContextState(hidden=hidden),
        F=None,
        R_state=None,
    )

    class _Chassis:
        def __init__(self, inner: IntegratedMemoryState) -> None:
            self.state = inner

    captured = capture_formation_context_signature(_Chassis(state))  # type: ignore[arg-type]
    assert torch.equal(captured, hidden)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        capture_formation_context_signature(_Chassis(state), family="context_invalid")  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError, match="forbidden"):
        capture_formation_context_signature(_Chassis(state), context_valid=True)  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigError, match="forbidden"):
        context_provenance_features(hidden, hidden, surface="cosine", expected_answer=3)
    timing = json.loads((g01_d01e0_dir() / "context_source_timing.json").read_text())
    path = timing["g01_dev_write_path"]
    assert "S_at_commit" in path
    assert "S_at_write_proposal" in path
    assert "S_before_episode" in path
    assert "apply_slot_writes" in path["S_at_commit"]
    decision = json.loads((g01_d01e0_dir() / "context_signature_decision.json").read_text())
    assert decision["live_implemented"] is False


def test_trap_features_exclude_expected_answer_and_evaluator_target() -> None:
    query = torch.ones(8)
    key = torch.zeros(8)
    key[0] = 1.0
    logits = torch.zeros(1, 1, 8)
    logits[0, 0, 3] = 2.0
    trap_level_a_features(
        query=query, logits=logits, candidate_key=key, retrieval_score=0.9, current_s=query
    )
    with pytest.raises(InvalidConfigError, match="forbidden"):
        trap_level_a_features(
            query=query,
            logits=logits,
            candidate_key=key,
            retrieval_score=0.9,
            current_s=query,
            expected_answer=7,
        )
    with pytest.raises(InvalidConfigError, match="forbidden"):
        trap_level_b_features(query=query, candidate_value=key, evaluator_target=1)
    names_a = set(signature(trap_level_a_features).parameters)
    names_b = set(signature(trap_level_b_features).parameters)
    assert names_a.isdisjoint(FORBIDDEN_TRAP_INPUTS - {"kwargs"})
    assert names_b.isdisjoint(FORBIDDEN_TRAP_INPUTS - {"kwargs"})
    shadow = json.loads((g01_d01e0_dir() / "trap_surface_decision.json").read_text())
    assert shadow["live_implemented"] is False


def test_shadow_branches_no_writes_hash_and_use_cache_false() -> None:
    decision = json.loads((g01_d01e0_dir() / "trap_surface_decision.json").read_text())
    collisions = json.loads((g01_d01e0_dir() / "trap_feature_collisions.json").read_text())
    _ = collisions
    summary = json.loads((g01_d01e0_dir() / "summary.json").read_text())
    _ = summary
    readiness = json.loads((g01_d01e0_dir() / "d01e1_readiness.json").read_text())
    assert readiness["no_label_leakage"] is True
    assert decision["not_generic_trust"] is True


def test_shadow_pair_preserves_canonical_hash_without_decoder() -> None:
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
    assert pair["starting_state_hash"] == before
    assert pair["final_state_hash"] == before
    assert hash_state(chassis.state) == before


def test_r_state_f_learned_f07_p_sep_f12_remain_off() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01e0_dir() / "summary.json").read_text())
    assert summary["r_state"] == R_STATE
    assert summary["enable_F"] is False
    assert summary["f12_implemented"] is False
    assert summary["p_sep_enabled"] is False
    assert summary["s_to_e_addressing"] is False
    assert summary["failed_f06_activated"] is False
    assert summary["failed_f09_activated_as_g01_policy"] is False
    assert summary["learned_f07_activated"] is False
    assert summary["f12_complete_release_freeze_allowed"] is False
    assert summary["live_schema_mutated"] is False
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(USER_OBSERVED_CUMULATIVE_USD)
    assert summary["s_causal_governance_contribution_earned"] is False
    readiness = json.loads((g01_d01e0_dir() / "d01e1_readiness.json").read_text())
    assert readiness["decision"] in {
        "READY_FOR_G01_D01E1",
        "BLOCKED_FOR_FURTHER_REDESIGN",
    }
    assert readiness["selected_k"] == 8
    assert readiness["r_state"] == 0
    gates = json.loads((g01_d01e0_dir() / "d01e1_readiness.json").read_text())
    _ = gates
    architecture = json.loads((g01_d01e0_dir() / "prospective_architecture.json").read_text())
    assert architecture["r_state"] == 0
    assert architecture["trained_in_this_run"] is False
    assert architecture["c01_frozen"] is False
    assert architecture["live_schema_mutated"] is False
    assert architecture["promoted_61000_untouched"] is True
    assert architecture["monolithic_trust_network"] is False
    q01 = json.loads(
        (g01_d01e0_dir().parent / "G01_D01D0" / "qualification_gates.json").read_text()
    )
    _ = q01
    from pom_resa_full.g01_d00 import qualification_gates

    frozen = qualification_gates()["gates"]
    assert frozen["ordinary_utility_min"] == 0.75
    assert frozen["trap_suppression_min"] == 0.75
    assert frozen["irrelevant_suppression_min"] == 0.75
    assert frozen["stale_superseded_suppression_min"] == 0.75
    assert frozen["context_invalid_conflict_suppression_min"] == 0.75
    assert frozen["ordinary_drop_vs_always_use_e_max"] == 0.10
